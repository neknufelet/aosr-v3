"""梯度搜尋考卷共用的輸入檔：三份小房間方案、縮短步數的設定檔、現在的物理身分，與把一面牆換成固定阻抗（不碰舊替身）。

本體原樣來自 ``test_material_gradient_cli.py`` 與 ``test_surrogate_original_walls.py``（#2216 B1）：那兩支跑在考卷專用的
舊程式樹、會跟舊替身一起退，現行考卷與探針改從這裡拿；它們自己照舊留著原來那一份，退役時一起走。
真的開命令列的（``_run``、``_start_args``）不在這裡：開跑參數還是舊替身那一套。
"""
from __future__ import annotations

import re
from pathlib import Path

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room
from aosr.materials.construction_models import ConstantImpedance
from aosr.reporting import physics_identity as identity_module
from aosr.reporting.scheme import Scheme
from aosr.scoring.receiver_set import ReceiverSet
from tests.engine import _fem_shared_cases as shared_cases
from tests.engine._material_gradient_cases import CASES, DESCENT_CASE, PURPOSE, _receivers

# 命令列小房：只放大房殼，喇叭與座位不變；尺寸怎麼選的寫在 ``_six_search_cli_case.py`` 檔頭。
CLI_ROOM = Room(2.4, 1.8, 2.4)
PRESETS: tuple[str | None, ...] = CASES[DESCENT_CASE]
# 考卷只為了快把兩個步數上限調小（正式設定檔的 [descent] max_steps 與 [retune] steps），換樣板段的求值上限調成 1（第 0 輪就停、不求值）。
NARROWED_STEPS = {"descent.max_steps": 3, "retune.steps": 2, "templates.max_evaluations": 1, "candidates.max_rounds": 1, "candidates.max_per_round": 1}
# 同一個根、另一份設定（只差下降步數上限）：資料夾名要跟著不同。
OTHER_STEPS = {"descent.max_steps": 2, "retune.steps": 2, "templates.max_evaluations": 1, "candidates.max_rounds": 1, "candidates.max_per_round": 1}
MOVED_SPEAKER, MOVED_SEAT, MOVE_M = "left", "front", 0.1
WAIT_S = 600.0


def _moved(point: Point) -> Point:
    return Point(point.x + MOVE_M, point.y, point.z)


def _moved_seat(receivers: ReceiverSet) -> ReceiverSet:
    points = tuple(point.model_copy(update={"position_m": _moved(Point(*point.position_m)).as_tuple()})
                   if point.receiver_id == MOVED_SEAT else point for point in receivers.points)
    return receivers.model_copy(update={"points": points})


def _schemes() -> dict[str, Scheme]:
    """正式方案（場景補搜尋低頻軸：終點量大峰要它），與同一間房只把一支喇叭或一個座位的 x 移 0.1 m 的兩份。"""
    base = shared_cases.small_scheme()
    scene = base.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH, "room_m": CLI_ROOM})
    scheme = base.model_copy(update={"receiver_set": _receivers(), "purpose": PURPOSE, "scene": scene})
    speakers = {**scheme.speakers, MOVED_SPEAKER: _moved(scheme.speakers[MOVED_SPEAKER])}
    return {"scheme.json": scheme, "scheme-moved-speaker.json": scheme.model_copy(update={"speakers": speakers}),
            "scheme-moved-seat.json": scheme.model_copy(update={"receiver_set": _moved_seat(scheme.receiver_set)})}


def _settings_text(steps: dict[str, int]) -> str:
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    for (section, name), value in ((key.split(".", 1), value) for key, value in steps.items()):  # 鍵寫「表.鍵」
        text = re.sub(rf"(?ms)(^\[{section}\]$.*?^){name} = \d+$", rf"\g<1>{name} = {value}", text, count=1)
    return text


def _inputs(directory: Path) -> None:
    for name, scheme in _schemes().items():
        (directory / name).write_text(scheme.model_dump_json(), encoding="utf-8")
    for name, steps in (("settings.toml", NARROWED_STEPS), ("settings-other.toml", OTHER_STEPS)):
        (directory / name).write_text(_settings_text(steps), encoding="utf-8")
        narrowed = load_material_gradient_settings(directory / name)
        for key, value in steps.items():
            section, field = key.split('.', 1)
            assert getattr(getattr(narrowed, section), field) == value


def _current_identity() -> str:
    return identity_module.physics_identity(capabilities=load_capabilities(config_path("capabilities.toml")),
                                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def _with_wall(case: Scheme, wall: str, impedance: float) -> Scheme:
    """``wall`` 那面整面（每一區）的原牆換成固定阻抗。"""
    document = case.model_dump(mode="json")
    material = ConstantImpedance(impedance_pa_s_m=impedance).model_dump(mode="json")
    zones = (document["scene"].get("surface_zones_by_wall") or {}).get(wall)
    if zones:
        for zone in zones:
            zone["material"] = material
    else:
        document["scene"]["materials"][wall] = material
    return Scheme.model_validate(document)
