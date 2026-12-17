"""輸入頁唯一的家具預設與快捷資料；只組方案，物理換算和驗證仍呼叫原零件。"""
from __future__ import annotations

import math
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.furniture_materials import FURNITURE_MATERIAL_KINDS
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.representative_speakers import load_representative_speakers
from aosr.config.construction_presets import load_construction_presets
from aosr.gui.construction_input import material_field_values, material_open_area_texts, web_scheme_problems
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme, material_form_spec, plain_problems, speaker_name
from aosr.gui import reference_only
from aosr.gui.labels import WALLS
from aosr.gui.material_editor import user_library_path
from aosr.gui.material_surfaces import new_opening_rows
from aosr.gui.room_facts import metres, room_facts
from aosr.gui.wall_words import draft_layout, draft_wall_words, front_wall_guess
from aosr.gui.zone_edit import zone_cut_defaults
from aosr.gui.zone_symmetry import symmetry_axis
from aosr.materials.construction_models import Assembly
from aosr.materials.library import builtin_entries, fixed_surface, full_library
from aosr.physics.report_surfaces import ZONE_WALL_FIELD
from aosr.reporting import furniture_layout
from aosr.reporting.display import FURNITURE_FIELDS, FURNITURE_KINDS, FURNITURE_MATERIALS
from aosr.reporting.scheme import FurnitureSpec, Scheme, absolute_furniture, project_facing, speaker_pair_ids
from aosr.search.furniture_prefilter import PLACEMENT_NAMES, scheme_placement_hits
from aosr.search.layout import cloud_center_xy, cloud_tilt_pose, cloud_tilt_stored


# 尺寸與來源只住這裡；下列位置已是施工單指定的相對座標，不在瀏覽器推算。
FURNITURE_DEFAULTS: dict[str, dict[str, object]] = {
    "sofa": {"item": {"furniture_id": "sofa", "kind": "sofa", "material": "fabric",
                       "width_m": 1.80, "depth_m": 0.75, "height_m": 0.65,
                       "placement": {"forward_m": 0.075, "left_m": 0.0, "bottom_height_m": 0.0, "yaw_deg": 0}},
             "description": "尺寸：老闆 2026-10-10，沿用決策紙第 21 條；材質、貼地與位置：主對話估，耳朵在背面前 0.30 公尺。"},
    "coffee_table": {"item": {"furniture_id": "table", "kind": "coffee_table", "material": "wood",
                               "width_m": 1.20, "depth_m": 0.60, "height_m": 0.03,
                               "placement": {"forward_m": 1.15, "left_m": 0.0, "bottom_height_m": 0.47, "yaw_deg": 0}},
                     "description": "尺寸與頂面高 0.50 公尺：老闆 2026-10-10；板厚、木質與位置：主對話估，近邊離耳朵 0.85 公尺。"},
    "desk": {"item": {"furniture_id": "table", "kind": "desk", "material": "wood",
                       "width_m": 1.40, "depth_m": 0.75, "height_m": 0.03,
                       "placement": {"forward_m": 0.825, "left_m": 0.0, "bottom_height_m": 0.72, "yaw_deg": 0}},
             "description": "尺寸與頂面高 0.75 公尺：老闆 2026-10-10；板厚、木質與位置：主對話估，近邊離耳朵 0.45 公尺。"},
    "ceiling_cloud": {"item": {"furniture_id": "cloud", "kind": "ceiling_cloud", "material": "absorptive_cloud",
                                "width_m": 1.35, "depth_m": 1.80, "height_m": 0.05},
                      "description": "尺寸與底面在天花板下 0.15 公尺：老闆 2026-10-10；材質、中心與角度規則：主對話估，中心在兩喇叭水平中點與主位的中間，深邊順面向軸；勾選時照現況算一次，搜尋時每個候選照自己的喇叭與座位重算水平中心（老闆 2026-10-26），高度與角度照這裡存的值。"},
}
CLOUD_CEILING_GAP_M = 0.15
# 工作／聆聽兩種模式（老闆 12-01）：除了耳高與家具，也帶 02 擺位搜尋的預設範圍；範圍數字住 listening_modes.toml。
MODE_RANGES_FILE = Path(__file__).with_name("listening_modes.toml")
SHORTCUTS: dict[str, dict[str, object]] = {
    "working": {"label": "工作", "ear_height_m": 1.20, "sofa": False, "table": "desk"},
    "listening": {"label": "聆聽", "ear_height_m": 1.05, "sofa": True, "table": "coffee_table"},
}
# 角色、可編輯的種類與相對角；座椅及非零相對角無法由此表單完整表達，保留唯讀。
ROLES: dict[str, list[str]] = {"sofa": ["sofa"], "table": ["coffee_table", "desk"], "cloud": ["ceiling_cloud"]}
RELATIVE_YAW = 0
MOUNTS = {"bookshelf": ["stand", "desk"], "floorstanding": ["floor"]}
INPUT_SHAPE_ERROR = "方案格式不完整，請先填好房間、喇叭與座位"
NON_FINITE_ERROR = "方案裡有不是有限的數字（無限大或非數），請改成一般數字"


class InputShapeError(ValueError):
    """表單使用者資料不完整或選項不合法；程式自身的錯誤不冒充這一種。"""


class InputEdit(BaseModel):
    """輸入頁一次填值請求；不在方案裡新增欄位。"""

    model_config = ConfigDict(extra="forbid")
    scheme: dict[str, object]
    action: Literal["furniture", "remove_furniture", "shortcut", "centre_axis", "setup", "speaker_kind", "representative", "mount", "wall_preset",
                    "follow_mount_height", "cloud_tilt"]
    value: str | bool
    wall: str | None = None


class CloudLayouts(BaseModel):
    """方案移位前後的快照，供網頁保持天雲相對規則中心的偏移。"""

    model_config = ConfigDict(extra="forbid")
    before: dict[str, object]
    after: dict[str, object]


def cloud_layout_centers(layouts: CloudLayouts) -> dict[str, tuple[float, float]]:
    return {"before": cloud_center_xy(checked_scheme(layouts.before)),
            "after": cloud_center_xy(checked_scheme(layouts.after))}


def new_openings(data_dir: Path | None) -> list[dict[str, str | None]]:
    """01「新增門窗」的清單（#1985）：內建加使用者自己的門窗，不列厚窗簾；使用者材料庫讀不進來只列內建（材料庫那一頁會講原因）。"""
    builtin = builtin_entries()
    try:
        entries = full_library(None if data_dir is None else user_library_path(data_dir))
    except (OSError, ValueError):
        entries = builtin
    return new_opening_rows(entries, frozenset(entry.id for entry in builtin))


def input_defaults(data_dir: Path | None = None) -> dict[str, object]:
    """唯讀端點：數字、准用材質、角色與擺法由伺服器給，中文名稱走名稱表。``data_dir`` 是使用者材料庫在的資料夾，沒給只有內建。"""
    speakers = load_representative_speakers(config_path("representative_speakers.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    limited = [p.id for p in presets if reference_only.reference_only(Assembly.model_validate(p.material))]
    return {"furniture": deepcopy(FURNITURE_DEFAULTS), "shortcuts": deepcopy(SHORTCUTS),
            # 01 自訂模式第一次打開時從哪組數字起填（老闆 12-05）：現在那個模式的表，認不出模式就工作模式。
            "mode_ranges": {name: mode_ranges(name) for name in SHORTCUTS},
            "roles": ROLES, "relative_yaw": RELATIVE_YAW, "mounts": MOUNTS,
            "construction_presets": [preset.model_dump(mode="json") for preset in presets],
            "preset_reference_words": dict.fromkeys(limited, reference_only.words()["band_words"]) if limited else {},
            "material_form": material_form_spec(),
            "materials": {kind: [material for material, kinds in FURNITURE_MATERIAL_KINDS.items() if kind in kinds]
                          for kind in FURNITURE_DEFAULTS},
            "representative_speakers": {kind: {"cabinet": getattr(speakers, kind).cabinet_fields_m()}
                                        for kind in MOUNTS},
            "zone_cut": zone_cut_defaults(), "new_openings": new_openings(data_dir)}


def editable_role(item: dict[str, object]) -> str | None:
    """只接住本頁能完整表達的固定角色；原件角度無法編輯時也不得抹成零。"""
    role = str(item.get("furniture_id"))
    if item.get("kind") not in ROLES.get(role, []):
        return None
    placement = cast(dict[str, object], item.get("placement", {}))
    return role if role == "cloud" or placement.get("yaw_deg") == RELATIVE_YAW else None


def _items(document: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], document.get("furniture") or [])


def _input_mapping(value: object, fields: tuple[str, ...]) -> dict[str, object]:
    if not isinstance(value, dict) or any(field not in value for field in fields):
        raise InputShapeError(INPUT_SHAPE_ERROR)
    return cast(dict[str, object], value)


def _check_furniture_shape(value: object) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise InputShapeError(INPUT_SHAPE_ERROR)
    for item in value:
        entry = _input_mapping(item, ("furniture_id", "kind", "material", "width_m", "depth_m", "height_m", "placement"))
        if any(not isinstance(entry[key], str) for key in ("furniture_id", "kind", "material")):
            raise InputShapeError(INPUT_SHAPE_ERROR)
        placement = _input_mapping(entry["placement"], ("yaw_deg",))
        if entry["kind"] == "ceiling_cloud":
            center = placement.get("bottom_center_m")
            if not isinstance(center, list | tuple) or len(center) != 3:
                raise InputShapeError(INPUT_SHAPE_ERROR)
        else:
            _input_mapping(placement, ("forward_m", "left_m", "bottom_height_m"))
        # 唯讀原件沒有半填格子；先核完整形狀，避免顯示字串時才噴型別或格式錯。
        if editable_role(entry) is None:
            FurnitureSpec.model_validate(entry)


def _finite_numbers(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_numbers(item) for item in value.values())
    if isinstance(value, list | tuple):
        return all(_finite_numbers(item) for item in value)
    return True


def check_input_shape(document: dict[str, object], capabilities: CapabilityTable,
                      directivity: DirectivityDefaults) -> None:
    """只核表單要讀寫的容器與欄位；半填的數字仍交正式驗證列原因。

    無限大或非數在這裡就擋：正式驗證會列原因，但回應帶回原值時 JSON 寫不出來，會變成 500（複查二）。
    """
    if not _finite_numbers(document):
        raise InputShapeError(NON_FINITE_ERROR)
    raw_scene = document.get("scene")
    if isinstance(raw_scene, dict) and raw_scene.get(ZONE_WALL_FIELD) is not None:
        problems = web_scheme_problems(document, capabilities=capabilities, directivity=directivity)
        wall_problems = tuple(problem for problem in problems if problem.path.startswith(f"scene.{ZONE_WALL_FIELD}"))
        if wall_problems:
            text = "；".join(str(row["text"]) for row in plain_problems(wall_problems, document))
            raise InputShapeError(text)
    scene = _input_mapping(document.get("scene"), ("room_m",))
    _input_mapping(scene["room_m"], ("Lx", "Ly", "Lz"))
    _input_mapping(scene.get(ZONE_WALL_FIELD) if scene.get(ZONE_WALL_FIELD) is not None
                   else scene.get("impedance_pa_s_per_m_by_wall"), ())
    if scene.get("scattering_by_wall") is not None:
        _input_mapping(scene["scattering_by_wall"], ())
    speakers = _input_mapping(document.get("speakers"), ())
    for point in speakers.values():
        _input_mapping(point, ("x", "y", "z"))
    receivers = _input_mapping(document.get("receiver_set"), ("points",))
    points = receivers["points"]
    if not isinstance(points, list):
        raise InputShapeError(INPUT_SHAPE_ERROR)
    has_primary = False
    for point in points:
        entry = _input_mapping(point, ("receiver_id", "role", "position_m"))
        has_primary = has_primary or entry["role"] == "primary"
        position = entry["position_m"]
        if not isinstance(position, list | tuple) or len(position) != 3:
            raise InputShapeError(INPUT_SHAPE_ERROR)
    if not has_primary:
        raise InputShapeError(INPUT_SHAPE_ERROR)
    _check_furniture_shape(document.get("furniture"))
    setup = document.get("speaker_setup")
    if setup is not None:
        entry = _input_mapping(setup, ("kind", "mount", "representative", "cabinet"))
        if not isinstance(entry["kind"], str) or entry["kind"] not in MOUNTS:
            raise InputShapeError(INPUT_SHAPE_ERROR)
        _input_mapping(entry["cabinet"], ())


def _has_table(document: dict[str, object]) -> bool:
    return any(item["kind"] in ROLES["table"] for item in _items(document))


def mount_options(document: dict[str, object], kind: str) -> list[str]:
    """全部茶几、書桌都能承托；多張原件桌面仍交原方案驗證拒收。"""
    has_table = _has_table(document)
    return [mount for mount in MOUNTS[kind] if mount != "desk" or has_table]


def _geometry_scheme(document: dict[str, object]) -> Scheme:
    # 箱體與家具格可能正在填（空白或高度不符），天雲定位只需既有房間、喇叭與座位。
    return Scheme.model_validate(document | {"furniture": None, "speaker_setup": None})


def default_furniture(kind: str, document: dict[str, object]) -> dict[str, object]:
    """天雲在勾選當下按現況定位、存房間座標；水平中心跟搜尋建候選共用 `cloud_center_xy` 那一條規則。"""
    item = deepcopy(cast(dict[str, object], FURNITURE_DEFAULTS[kind]["item"]))
    if kind == "ceiling_cloud":
        scheme = _geometry_scheme(document)
        x, y = cloud_center_xy(scheme)
        try:
            fx, _ = project_facing(scheme)
        except ValueError as exc:
            raise InputShapeError(str(exc)) from exc
        item["placement"] = {"bottom_center_m": [x, y, scheme.scene.room_m.Lz - CLOUD_CEILING_GAP_M],
                             "yaw_deg": 90 if fx else 0}
    return item


def _replace_role(document: dict[str, object], role: str, item: dict[str, object] | None) -> None:
    original = _items(document)
    if any(old.get("furniture_id") == role and editable_role(old) != role for old in original):
        raise InputShapeError("同代號的原件這一頁不能改，請保留原方案")
    replaced = False
    result: list[dict[str, object]] = []
    for old in original:
        if editable_role(old) != role:
            result.append(old)
        elif item is not None:
            result.append(item)
            replaced = True
    if item is not None and not replaced:
        result.append(item)
    document["furniture"] = result or None


def _shortcut(document: dict[str, object], name: str) -> None:
    preset = SHORTCUTS[name]
    receivers = cast(dict[str, list[dict[str, object]]], document["receiver_set"])["points"]
    if not receivers or any(not isinstance(cast(list[object], point["position_m"])[2], int | float)
                            for point in receivers):
        raise InputShapeError("請先填好主位與周圍點的高度，再按快捷")
    primary = next(point for point in receivers if point["role"] == "primary")
    delta = cast(float, preset["ear_height_m"]) - cast(list[float], primary["position_m"])[2]
    setup = cast(dict[str, object] | None, document.get("speaker_setup"))
    # 喇叭放在一張不是這一頁建的桌子上（自訂代號）：那張就是承托桌，照唯讀原件留著，不另加一張讓整份存不進去（第 3 組 2-11）。
    held = bool(setup) and cast(dict[str, object], setup)["mount"] == "desk" and any(
        item.get("kind") in ROLES["table"] and item.get("furniture_id") != "table" for item in _items(document))
    for role, kind in (("sofa", "sofa" if preset["sofa"] else None), ("table", str(preset["table"]))):
        # 快捷只填能改的角色；同代號唯讀原件保持原樣，其他格子照樣填。
        if (role == "table" and held) or any(item["furniture_id"] == role and editable_role(item) is None
                                             for item in _items(document)):
            continue
        # 已經是這個模式要的那一種就不重建：另一個分頁改過存好的尺寸不被預設蓋回去（Astra 審第二步第 3 組 2-09）。
        if kind and any(editable_role(item) == role and item["kind"] == kind for item in _items(document)):
            continue
        _replace_role(document, role, default_furniture(kind, document) if kind else None)
    # 只動主位與周圍點（02 搬座位同一條規矩）：另外加的獨立座位高度是人自己定的（Astra 審 #1557 第 5 條）。
    for point in receivers:
        if point["role"] not in ("primary", "surrounding"):
            continue
        position = cast(list[float], point["position_m"])
        point["position_m"] = [position[0], position[1], position[2] + delta]
    # 喇叭放桌面或落地：高度跟著新的桌子走，不然換了模式整份存不進去（01、02 同一條，Astra 審 #1557 第 6 條）。
    if setup:
        _follow_mount_height(document, setup)


def _centre_axis(document: dict[str, object]) -> None:
    """沿房間橫向平移左右聲道與整組聆聽點，保留各點間距與獨立座位的位置。"""
    try:
        scheme = checked_scheme(document)
    except SchemeProblemsError as exc:
        raise InputShapeError(exc.first_fix()) from exc
    axis = symmetry_axis(scheme)
    if isinstance(axis, str):
        raise InputShapeError(axis)
    if axis.centred:
        return
    coordinate, index, width = (("y", 1, scheme.scene.room_m.Ly) if axis.along == "x"
                                else ("x", 0, scheme.scene.room_m.Lx))
    shift = width / 2 - axis.across_m
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    for name in speaker_pair_ids(scheme):
        speakers[name][coordinate] = scheme.speakers[name].as_tuple()[index] + shift
    receivers = cast(dict[str, list[dict[str, object]]], document["receiver_set"])
    for entry, point in zip(receivers["points"], scheme.receiver_set.points, strict=True):
        if point.role in ("primary", "surrounding"):
            position = list(point.position_m)
            position[index] += shift
            entry["position_m"] = position


def default_speaker_setup() -> dict[str, object]:
    """還沒設喇叭時補的那一組：代表書架、放腳架（02 勾喇叭設定、01 搜房型開跑那一份都用它）。"""
    data = cast(dict[str, dict[str, object]], input_defaults()["representative_speakers"])
    return {"kind": "bookshelf", "mount": "stand", "representative": True, "cabinet": data["bookshelf"]["cabinet"]}


def _speaker_edit(document: dict[str, object], action: str, value: str | bool) -> None:
    if action == "setup":
        if not value:
            document.pop("speaker_setup", None)
            return
        document["speaker_setup"] = default_speaker_setup()
        return
    setup = cast(dict[str, object], document.get("speaker_setup"))
    if not setup and action == "follow_mount_height":
        return  # 還沒設喇叭就沒有擺法可跟：02 換模式時頁面照例叫這一條，不准讓整件換模式失敗（逐塊審主線 02 A1）
    if not setup:
        raise InputShapeError("先勾選喇叭設定")
    if action == "speaker_kind":
        if value not in MOUNTS:
            raise InputShapeError("喇叭類型只收書架或落地")
        setup["kind"] = value
        setup["mount"] = mount_options(document, str(value))[0]
    elif action == "representative":
        if not isinstance(value, bool):
            raise InputShapeError("代表模型要填真假值")
        setup["representative"] = value
    elif action == "follow_mount_height":
        _follow_mount_height(document, setup)
        return
    elif action == "mount":
        if value not in mount_options(document, str(setup["kind"])):
            raise InputShapeError("這種擺法不能選；放桌面要先選前方桌面，書架放腳架或桌面、落地放地面")
        setup["mount"] = value
    if action in ("speaker_kind", "representative") and setup["representative"]:
        models = cast(dict[str, dict[str, object]], input_defaults()["representative_speakers"])
        setup["cabinet"] = models[str(setup["kind"])]["cabinet"]


def _filled(value: object, words: str) -> float:
    """擺法要用的那一格：清空（null）或不是一般數字時回中文原因，不讓 float(None) 變成伺服器錯誤（agy 第二輪 N-02）。"""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InputShapeError(f"{words}還沒填，填好再改喇叭高度")
    return float(value)


def _follow_mount_height(document: dict[str, object], setup: dict[str, object]) -> None:
    """落地、放桌面的喇叭高度由擺法決定（validation 的 _speaker_height_problems 同一條式子）：兩支都搬到那個高度。
    02 換類型時用（老闆 12-01 喇叭搬到 02，那裡沒有座標格可以手改 z）；腳架高度人定，不動。"""
    if setup["mount"] == "stand":
        return
    centre = _filled(cast(dict[str, object], setup["cabinet"]).get("acoustic_center_above_bottom_m"), "箱體的聲學中心離箱底")
    height = centre
    if setup["mount"] == "desk":
        table = next((item for item in _items(document) if item.get("kind") in ("coffee_table", "desk")), None)
        placement = None if table is None else cast(dict[str, object], table["placement"])
        if table is None or placement is None or "bottom_height_m" not in placement:
            raise InputShapeError("放桌面要先有跟著主位的桌子")
        height = _filled(placement["bottom_height_m"], "桌子的底面高") + _filled(table.get("height_m"), "桌子的板厚") + centre
    for point in cast(dict[str, dict[str, object]], document["speakers"]).values():
        point["z"] = height


def _cloud_tilt(document: dict[str, object], value: str | bool) -> None:
    """02 天雲固定傾角：照搜尋同一條換算（正負照天雲深度方向與聆聽方向，cloud_tilt_stored），最高點留在原高、
    傾斜那一端往下（cloud_tilt_pose）；以前直接寫裸值，正方向跟搜尋相反、角度大了會穿出天花（Astra 審包三＋四第 5 條）。"""
    try:
        wanted = float(str(value))
    except ValueError as error:
        raise InputShapeError("傾角要填數字") from error
    if isinstance(value, bool) or not math.isfinite(wanted) or abs(wanted) >= 90.0:
        raise InputShapeError("傾角要在 −90° 到 90° 之間")
    cloud = next((item for item in _items(document) if item.get("kind") == "ceiling_cloud"), None)
    if cloud is None:
        raise InputShapeError("這份方案沒有天雲")
    placement = cast(dict[str, object], cloud["placement"])
    try:
        facing = project_facing(Scheme.model_validate(document))
        tilt = cloud_tilt_stored(float(cast(float, placement["yaw_deg"])), facing, wanted)
    except (ValidationError, ValueError) as error:
        raise InputShapeError(f"定不出天雲往哪邊傾：{error}") from error
    centre = list(cast(list[float], placement["bottom_center_m"]))
    centre[2] = cloud_tilt_pose(float(cast(float, cloud["depth_m"])), float(cast(float, cloud["height_m"])), float(centre[2]),
                                float(cast(float, placement.get("tilt_deg") or 0.0)), tilt)
    placement["bottom_center_m"] = centre
    placement["tilt_deg"] = tilt


def edit_input(request: InputEdit, capabilities: CapabilityTable,
               directivity: DirectivityDefaults) -> dict[str, object]:
    """只回一份填好的方案；不存檔、不改喇叭 z、不改不能編輯的原件。"""
    document = deepcopy(request.scheme)
    if request.action == "wall_preset":
        # 先換再核：指定那面牆的壞值被預設蓋掉；別面牆的壞值照樣由形狀檢查點名，牆以外的半填數字照其他動作留給正式驗證。
        _wall_preset(document, request.wall, request.value)
        check_input_shape(document, capabilities, directivity)
        return document
    check_input_shape(document, capabilities, directivity)
    if request.action == "centre_axis":
        _centre_axis(document)
        problems = web_scheme_problems(document, capabilities=capabilities, directivity=directivity)
        if problems:
            raise InputShapeError(f"無法一起置中：{plain_problems(problems, document)[0]['text']}")
        return document
    had_table = _has_table(document)
    action, value = request.action, request.value
    if action == "furniture":
        if value not in FURNITURE_DEFAULTS:
            raise InputShapeError("這一頁只提供沙發、茶几、書桌與天雲")
        item = default_furniture(str(value), document)
        _replace_role(document, str(item["furniture_id"]), item)
    elif action == "remove_furniture":
        if value not in ROLES:
            raise InputShapeError("這一頁沒有這個家具角色")
        _replace_role(document, str(value), None)
    elif action == "shortcut":
        if value not in SHORTCUTS:
            raise InputShapeError("快捷只收工作或聆聽")
        _shortcut(document, str(value))
    elif action == "cloud_tilt":
        _cloud_tilt(document, value)
    else:
        _speaker_edit(document, action, value)
    setup = cast(dict[str, object] | None, document.get("speaker_setup"))
    if setup and setup["mount"] == "desk" and had_table and not _has_table(document):
        setup["mount"] = mount_options(document, str(setup["kind"]))[0]
    return document


def _wall_preset(document: dict[str, object], wall: str | None, value: str | bool) -> None:
    """預設原樣填進方案；本頁不建立材料模型，後續仍走完整方案驗證。"""
    presets = cast(list[dict[str, object]], input_defaults()["construction_presets"])
    preset = next((preset for preset in presets if preset["id"] == value), None)
    scene = _input_mapping(document.get("scene"), ())
    zones = scene.get(ZONE_WALL_FIELD)
    if wall not in WALLS or preset is None or not isinstance(zones, dict):
        raise InputShapeError("請選六面牆之一與清單中的構造")
    entries = zones.get(wall)
    if isinstance(entries, list) and any(isinstance(entry, dict) and entry.get("area") == "rectangle" for entry in entries):
        raise InputShapeError("這一面已經分區：構造預設只換整面一區的牆，分區的牆在立面圖上逐區改")
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        raise InputShapeError(INPUT_SHAPE_ERROR)
    entry = entries[0]
    if entry.get("area") != "whole_wall":
        raise InputShapeError(INPUT_SHAPE_ERROR)
    material = entry.get("material")
    if isinstance(material, dict) and material.get("kind") == "measured_impedance":
        material["base_assembly"] = deepcopy(preset["material"])
    elif isinstance(material, dict) and material.get("kind") == "mounted_on_wall":
        # 「換原本的牆」：貼了構造的那一面只換貼層背後的牆，貼層與它的散射照留（逐塊審主線第二步「構造與實測輸入」高 2-01）。
        material["wall"] = deepcopy(preset["material"])
    else:
        # 整面換掉：材料帶來的散射一起拿掉，回到這面牆的一般值（同上高 2-03：修前計算照舊用上一種材料的散射）。
        entry["material"] = deepcopy(preset["material"])
        entry.pop("scattering", None)


def _readonly_text(item: dict[str, object]) -> str:
    name = FURNITURE_KINDS.get(str(item["kind"]), "家具")
    material = FURNITURE_MATERIALS.get(str(item["material"]), "未識別材質")
    dimensions = "、".join(f"{FURNITURE_FIELDS[key][0]} {float(cast(float, item[key])):.12g} 公尺"
                          for key in ("width_m", "depth_m", "height_m"))
    placement = cast(dict[str, object], item["placement"])
    if "bottom_center_m" in placement:
        coords = "、".join(f"{axis} {n:.12g}" for axis, n in zip("xyz", cast(list[float], placement["bottom_center_m"]), strict=True))
        position = f"房間底面中心 {coords} 公尺"
    else:
        position = "、".join(f"{FURNITURE_FIELDS[key][0]} {cast(float, placement[key]):.12g} 公尺"
                            for key in ("forward_m", "left_m", "bottom_height_m"))
    return f"{name}（{item['furniture_id']}）：{material}；{dimensions}；{position}；角度 {placement['yaw_deg']} 度。這一頁不能改，存檔原樣保留。"


def input_field_values(document: dict[str, object]) -> dict[str, dict[str, object]]:
    """數字格的顯示字串由伺服器格式化；另外帶原值，未手改時存檔不因顯示捨入失真。"""
    values: dict[str, object] = {}
    scene = cast(dict[str, object], document.get("scene", {}))
    for name, prefix in (("room_m", "room"), ("impedance_pa_s_per_m_by_wall", "wall"), ("scattering_by_wall", "scatter")):
        for key, value in cast(dict[str, object], scene.get(name) or {}).items():
            values[f"{prefix}-{key}"] = value
    values.update(material_field_values(document))
    for identifier, point in cast(dict[str, dict[str, object]], document.get("speakers", {})).items():
        for axis, value in point.items():
            values[f"speaker-{identifier}-{axis}"] = value
    receivers = cast(dict[str, object], document.get("receiver_set", {}))
    for point in cast(list[dict[str, object]], receivers.get("points", [])):
        for axis, value in zip("xyz", cast(list[object], point["position_m"]), strict=True):
            values[f"receiver-{point['receiver_id']}-{axis}"] = value
    for item in _items(document):
        role = editable_role(item)
        if role is None:
            continue
        for key in ("width_m", "depth_m", "height_m"):
            values[f"furniture-{role}-{key}"] = item[key]
        placement = cast(dict[str, object], item["placement"])
        if role == "cloud":
            for axis, value in zip("xyz", cast(list[object], placement["bottom_center_m"]), strict=True):
                values[f"furniture-{role}-{axis}"] = value
        else:  # 跟著主位那幾件的 x、y 照預覽換算的房間座標寫（app.js 的 showFurnitureCoordinates），這裡只給底面高
            values[f"furniture-{role}-bottom_height_m"] = placement["bottom_height_m"]
    setup = cast(dict[str, object] | None, document.get("speaker_setup"))
    if setup:
        for key, value in cast(dict[str, object], setup["cabinet"]).items():
            values[f"cabinet-{key}"] = value
    return {key: {"value": value, "text": f"{value:.12g}" if isinstance(value, int | float) else ""}
            for key, value in values.items()}


def placement_warnings(document: dict[str, object]) -> list[str]:
    """#753：建搜尋才查的三條擺放問題，輸入頁先提醒、不擋存檔（輸入頁不比方案驗證嚴）。

    規則只住搜尋那一支（`src/aosr/search/furniture_prefilter.py::scheme_placement_hits`），這裡只把結果寫成中文。
    方案還驗不過、或家具換不出位置（例如定不出前牆）時不提醒，原因交正式檢查列。
    之後一支一支查：一支喇叭跟主位在同一個水平位置、定不出箱體朝向（正式檢查不擋這種），只那一支寫查不了，
    不吃掉另一支的提醒。
    """
    contact_rel = furniture_contact_rel(default_precision_contracts_path())
    try:
        scheme = Scheme.model_validate(document)
        furniture_layout.furniture_boxes(scheme, contact_rel=contact_rel)
    except ValueError:
        return []
    kinds = {item.furniture_id: item.kind.value for item in scheme.furniture or ()}
    lines: list[str] = []
    for speaker_id in scheme.speakers:
        name = speaker_name(document, speaker_id)
        try:
            hits = scheme_placement_hits(scheme, contact_rel=contact_rel, speaker_ids=(speaker_id,))
        except ValueError:
            lines.append(f"提醒：{name}跟主位在同一個水平位置，定不出箱體朝向，這一支的擺放這一頁先查不了。")
            continue
        lines.extend(f"提醒：{name}的{PLACEMENT_NAMES[hit.reason]}"
                     f"（{FURNITURE_KINDS.get(kinds.get(hit.furniture_id, ''), '家具')}，{hit.furniture_id}），"
                     f"差 {hit.amount_m:.12g} 公尺。存檔與計算照常；建搜尋時這個擺法會被拒收。" for hit in hits)
    return lines


def mode_ears() -> dict[str, float]:
    """每個模式的耳高：02 拿來認之前那一場是哪個模式搜的（設定檔沒存模式，只存耳高）。"""
    return {name: cast(float, preset["ear_height_m"]) for name, preset in SHORTCUTS.items()}


def mode_ranges(posture: str | None) -> object:
    """這個模式的 02 擺位搜尋預設範圍；認不出模式回 None（02 照現在位置前後放）。"""
    if posture is None:
        return None
    with MODE_RANGES_FILE.open("rb") as handle:
        return tomllib.load(handle)[posture]


MODE_WORDS = {"spacing_m": "喇叭間距", "listening_distance_m": "座位離喇叭", "front_distance_m": "喇叭離前牆"}


def mode_text(posture: str | None) -> str:
    """01 模式那一排底下一行：搜房型照哪個範圍找喇叭和座位（照 listening_modes.toml 寫，room_search.py 照同一張表搜）。"""
    if posture is None:
        return "沒選模式：搜房型在整間房找喇叭和座位"
    table = cast(dict[str, dict[str, float]], mode_ranges(posture))
    spans = "、".join(f"{word} {table[key]['low']:g}–{table[key]['high']:g} 公尺" for key, word in MODE_WORDS.items())
    # 房型範圍比模式小時，送去搜的上限裁到房間（room_search.py）；這一行寫明，不讓人以為照原數字搜（Astra 審 #1557 第 9 條）。
    return f"搜房型照這個找：{spans}（超出房間的部分裁掉）"


def current_posture(document: dict[str, object]) -> str | None:
    """主位高度、沙發、桌面剛好是哪一個快捷按出來的樣子（輸入頁主位那一行的「已按下」）；都不是回 None。

    方案沒有存「現在是哪一種姿勢」這一格，只能照資料比：高度比寫出來的字（到公分），沙發、桌面只看代號是固定角色的那幾件。
    """
    layout = draft_layout(document)
    if layout is None:
        return None
    height = metres(layout.receiver_set.primary.position_m[2])
    # 認姿勢只看代號與種類、不看角度：轉了 90° 的工作桌這一頁改不了，但它還是工作桌（Astra 審第二步第 3 組 2-10）。
    roles = {role: str(item["kind"]) for item in _items(document)
             if item.get("kind") in ROLES.get(role := str(item.get("furniture_id")), [])}
    for name, preset in SHORTCUTS.items():
        if (height == metres(cast(float, preset["ear_height_m"])) and ("sofa" in roles) == preset["sofa"]
                and roles.get("table") == preset["table"]):
            return name
    return None


def input_preview(document: dict[str, object], capabilities: CapabilityTable,
                  directivity: DirectivityDefaults) -> dict[str, object]:
    """房間座標只呼叫 absolute_furniture；高度訊息直接用原驗證回的中文句。"""
    check_input_shape(document, capabilities, directivity)
    items = _items(document)
    furniture_items = [{"furniture_id": item["furniture_id"], "role": editable_role(item),
                        "editable": editable_role(item) is not None} for item in items]
    controls = {role: not any(item["furniture_id"] == role and editable_role(item) is None for item in items)
                for role in ROLES}
    readonly = [{"item": item, "text": _readonly_text(item)} for item in items if editable_role(item) is None]
    setup = cast(dict[str, object] | None, document.get("speaker_setup"))
    problems = web_scheme_problems(document, capabilities=capabilities, directivity=directivity)
    heights: dict[str, str] = {}
    for problem in problems:
        if "跟擺法推出值不同" in problem.message:
            # 逐支保留完整驗證句（不用合併後的路徑猜喇叭代號，代號可含點）。
            for identifier in cast(dict[str, object], document["speakers"]):
                if problem.path == f"speakers.{identifier}.z":
                    heights[identifier] = str(plain_problems((problem,), document)[0]["text"])
    # 每件家具的房間底面中心（x、y、z 公尺）：沙發、茶几存的是跟著主位的前方、左方，01 的格子照這一份寫房間座標（老闆 12-02）。
    coordinates: dict[str, list[float]] = {}
    hint = ""
    front: str | None = None
    try:
        scheme = Scheme.model_validate(document)
        front = front_wall_guess(scheme)  # 01 自訂模式在平面圖上畫範圍框，從哪面牆量起（搜房型同一個猜法）
        for item in absolute_furniture(scheme, include_chairs=True) or ():
            x, y, z = item.bottom_center_m
            coordinates[item.furniture_id] = [x, y, z]
        if setup and setup["mount"] == "stand" and len({point.z for point in scheme.speakers.values()}) > 1:
            hint = "搜尋只用一個高度，兩支要一樣"
    except ValueError:
        # 半填表單由正式檢查列原因，座標清掉，避免舊座標配新格子。
        pass
    open_areas = material_open_area_texts(document)
    return {**({"open_area_texts": open_areas} if open_areas else {}),
            "readonly": readonly, "coordinates": coordinates, "height_problems": heights,
            "placement_warnings": placement_warnings(document),
            "furniture_items": furniture_items, "furniture_controls": controls,
            "field_values": input_field_values(document),
            # 牆名跟著喇叭與主位走（#1134）；別格填錯照樣排得出來，房間、喇叭、座位本身不對才退回座標名。
            "wall_names": draft_wall_words(document),
            # 輸入頁右卡「這間房現在」的四句與姿勢（#1265），字由這裡排。
            "room_facts": {**room_facts(document), "posture": (posture := current_posture(document)),
                           "mode": mode_text(posture), "front_wall": front},
            "stand_hint": hint, "mounts": mount_options(document, str(setup["kind"])) if setup else []}


# 開一間新的房間（「開新房間」選參考範本，/api/example?template=reference&new=1）：老闆 11-30 初始材質預設一般硬牆面，
# 不帶範本測試用的 4ρc（1,646.4 Pa·s/m）；範本檔本身不動（考卷與計算身分用它）。
NEW_ROOM_SURFACE = "hard_surface_average"


def new_room(scheme: Scheme) -> Scheme:
    """開新房間：六面一般硬牆面，再按一次「工作模式」（老闆 12-03：01 一開始就選模式、新房間預設工作）。"""
    document = on_hard_walls(scheme).model_dump(mode="json")
    _shortcut(document, "working")
    return Scheme.model_validate(document)


def on_hard_walls(scheme: Scheme) -> Scheme:
    """六面各整面一區、材料是 ``NEW_ROOM_SURFACE`` 那一筆；其他照範本。"""
    entry, = [item for item in builtin_entries() if item.id == NEW_ROOM_SURFACE]
    surface = fixed_surface(entry)
    if surface is None:
        raise ValueError(f"材料庫的「{NEW_ROOM_SURFACE}」不是整面的材料")
    document = scheme.model_dump(mode="json")
    scene = document["scene"]
    walls = scene.pop("impedance_pa_s_per_m_by_wall") or {}
    material = surface.model_dump(mode="json")
    scene["surface_zones_by_wall"] = {wall: [{"area": "whole_wall", "material": material}] for wall in walls}
    return Scheme.model_validate(document)
