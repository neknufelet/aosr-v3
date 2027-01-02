"""網頁「自訂房間」那一頁的高音背景計算：一份 Rhino 檔加每個圖層的材料，算反射路徑、回聲圖、衰減與逐頻能量。

跟低頻那一支（:mod:`aosr.reporting.room_shell_run`）吃同一份快照（模型檔路徑、每個圖層凍結下來的材料庫材料，
硬牆是 None），阻抗也用同一支 :func:`~aosr.physics.layer_impedance.normal_impedance` 在高音的頻率軸上算；
垂直入射那一列只給散射權重與晚期吸音用；反射路徑的每一次反彈照自己的入射角從材料求阻抗，跟正式報表同一支
（#2077，:mod:`aosr.physics.shell_bounce_impedance`）。輸出一份 JSON 給網頁畫圖。晚期分格與形狀因子只看房間，算一次；路徑表每支喇叭各算一次。

- 喇叭當全向聲源（自訂房間還沒有喇叭指向性可選）。
- 散射係數跟著每個圖層的材料走（材料庫那一筆的 ``scattering``）；材料沒帶、或選硬牆，就用材料預設值。
- 「硬牆」那一檔用 :data:`~aosr.config.shell_lane.SHELL_HARD_WALL_IMPEDANCE_RATIO` 倍 ρc。
- 被擋掉的路徑：同一張路徑表把遮擋拿掉再算一次，多出來的那幾條就是被天雲、板子擋掉的。
  這一頁的天雲、板子是 Rhino 檔裡的造型，不是方案的家具：造型遮擋仍是全頻硬判（整條有或沒有），沒有套用方案家具的
  板邊漸變（#702，:mod:`aosr.physics.fresnel_edge`）。
- 嵌在牆上的喇叭（貼著外殼或房內造型那一面）沿那一面的法線往空氣那一側挪 :data:`SPEAKER_WALL_NUDGE_M` 才算得了鏡像。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray

from aosr import runtime
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, GEOMETRIC_LANE_FREQUENCIES_HZ
from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M, SHELL_HARD_WALL_IMPEDANCE_RATIO, SHELL_PATCH_EDGE_M
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.rhino_room import RhinoRoomError
from aosr.geometry.room_files import read_room_file
from aosr.geometry.room_shell import MAIN_SEAT, RoomShell, check_room_shell, plain_position, signed_volume
from aosr.geometry.shell_faces import ShellFaces, locate_on_planes, make_occluders, shell_faces
from aosr.materials.library import LibraryEntry, preview_material, scattering_on_axis
from aosr.physics.layer_impedance import normal_impedance
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_geometric_lane import ShellAcoustics, scattered_path_pressures, solve_shell_geometric_lane
from aosr.physics.shell_late_energy import ShellLateGeometry, shell_late_geometry, solve_shell_late_energy_by_order
from aosr.physics.shell_paths import ShellPathTable, shell_path_table
from aosr.physics.wall_surfaces import impedance_absorption_rows
from aosr.reporting.room_shell_picture import layer_color
from pydantic import TypeAdapter

# 回聲圖每條反射的大小取這一段頻率的平均（人耳最敏感、反射最分得出來的那一段）。
ECHO_BAND_HZ = (500.0, 2000.0)
# 衰減圖：逐階算到降 60 dB（每一階換成「平均自由路徑 ÷ 聲速」的時間）。要算幾階先用平均吸音率估
# （降 60 dB 要 ln(10⁶)/(−ln(1−ᾱ)) 階），多算一倍留給吸音不平均的房間，最多 DECAY_MAX_ORDERS 階。
DECAY_FLOOR_DB = -60.0
DECAY_MAX_ORDERS = 3000
DECAY_MAX_POINTS = 240
# 衰減圖與殘響時間取 1 kHz 那一點（材料的吸音隨頻率變，畫一條就挑人耳最敏感那一段的中間）。
DECAY_FREQUENCY_HZ = 1000.0
# 嵌牆喇叭往房內挪的距離（公尺）：5 毫米，一階反射的路程只多一公分，回聲圖上看不出來。
SPEAKER_WALL_NUDGE_M = 0.005
# 喇叭離聽位比這個近就不算（回聲圖以直達聲當 0 dB，距離是 0 就沒有基準）。
MIN_SPEAKER_SEAT_M = 0.1
OMNI = SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL)
_ENTRY: TypeAdapter[LibraryEntry] = TypeAdapter(LibraryEntry)
FloatArray = NDArray[np.float64]
# 不是我們寫給人看的那幾句（程式庫丟的英文、程式自己的核對）時，錯誤輸出印的那一句。
GENERAL_REFUSAL = "高音這一跑沒算成，房間模型可能有地方不對，請檢查後重新匯入"


class RoomShellHighRefused(ValueError):
    """這一跑不算的原因，是寫給人看、使用者照著改得了的那一句白話：:func:`main` 照原樣印到錯誤輸出（網頁把它最後幾行
    原樣顯示）。其餘的錯一律換成 :data:`GENERAL_REFUSAL`，不靠比對字句分（照低頻那一支的分法，逐塊審主線第五步協調方追加）。"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.reporting.room_shell_high_run")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine-commit", required=True)
    parser.add_argument("--capabilities", type=Path, required=True)
    # 只給考卷切粗一點省時間，網頁不傳。
    parser.add_argument("--patch-edge-m", type=float, default=SHELL_PATCH_EDGE_M)
    return parser


def high_frequencies() -> tuple[float, ...]:
    """高音那一路的頻率軸：正式細軸從低頻有限元素交棒那一點以上。"""
    return tuple(f for f in GEOMETRIC_LANE_FREQUENCIES_HZ if f >= FEM_GEOMETRIC_CROSSOVER_CAP_HZ)


def _surfaces(chosen: Mapping[str, object], layers: tuple[str, ...], *, density: float, c: float) -> BounceSurfaces:
    """每個圖層的材料本身，照入射角求反彈的阻抗用；硬牆是 None（哪個角度都用那一個固定數）。"""
    missing = next((name for name in layers if name not in chosen), None)
    if missing is not None:
        raise RoomShellHighRefused(f"圖層「{missing}」沒有選材料")
    return BounceSurfaces(
        layers, tuple(None if chosen[name] is None else preview_material(_ENTRY.validate_python(chosen[name]))
                      for name in layers), tuple(f"圖層 {name}" for name in layers), density, c)


def _impedances(surfaces: BounceSurfaces, frequencies: tuple[float, ...], *,
                density: float, c: float) -> dict[str, tuple[complex, ...]]:
    """每個圖層逐頻的垂直入射阻抗；硬牆（None）用 :data:`SHELL_HARD_WALL_IMPEDANCE_RATIO` 倍 ρc。"""
    out: dict[str, tuple[complex, ...]] = {}
    for name, material in zip(surfaces.layers, surfaces.materials, strict=True):
        if material is None:
            out[name] = (complex(SHELL_HARD_WALL_IMPEDANCE_RATIO * density * c),) * len(frequencies)
            continue
        try:
            value, _ = normal_impedance(material, frequencies, density_kg_m3=density, sound_speed_m_s=c)
        except ValueError as exc:
            raise RoomShellHighRefused(f"圖層 {name}：{exc}") from exc
        if value is None:
            raise RoomShellHighRefused(f"圖層 {name}：材料沒有給阻抗")
        out[name] = (complex(value),) * len(frequencies) if isinstance(value, (int, float)) else tuple(value)
    return out


def _scatterings(chosen: Mapping[str, object], layers: tuple[str, ...],
                 frequencies: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    """每個圖層逐頻的散射係數：材料自己帶的；沒帶、或硬牆（None），就是材料預設值。"""
    return {name: scattering_on_axis(None if chosen[name] is None else _ENTRY.validate_python(chosen[name]), frequencies)
            for name in layers}


def _room_volume(room: RoomShell) -> float:
    """空氣體積：外殼圍的減掉每個造型自己的體積。"""
    return abs(signed_volume(room.shell)) - sum(abs(signed_volume(solid.triangles)) for solid in room.solids)


def _polyline(table: ShellPathTable, index: int) -> list[list[float]]:
    points = [list(table.source)]
    points += [[round(float(v), 4) for v in table.bounce_points[index, b]]
               for b in range(table.max_order) if table.bounce_layer[index, b] >= 0]
    return [*points, list(table.receiver)]


def _via(table: ShellPathTable, index: int) -> list[str]:
    return [table.layers[int(table.bounce_layer[index, b])] for b in range(table.max_order)
            if table.bounce_layer[index, b] >= 0]


def _blocked(faces: ShellFaces, table: ShellPathTable) -> list[dict[str, object]]:
    """拿掉遮擋重算一次，多出來（反彈面序列不在原表裡）的就是被擋掉的路徑。"""
    free = shell_path_table(dataclasses.replace(faces, occluders=make_occluders(())), table.source, table.receiver,
                            max_order=table.max_order, tol_m=SHELL_GEOMETRY_TOL_M)
    kept = {tuple(int(v) for v in row) for row in table.bounce_plane}
    return [{"points": _polyline(free, i), "order": int(free.order[i]), "via": _via(free, i)}
            for i in range(free.path_count) if tuple(int(v) for v in free.bounce_plane[i]) not in kept]


def _pushed_off(moved: FloatArray, plane: int, faces: ShellFaces, behind_m: float) -> FloatArray:
    """點在這一面前後的帶子裡（空氣那一側到離面 ``plane_front`` + 內移距離、另一側到 ``behind_m``），而且投影落在
    這一面的三角形上（凹牆、造型的延伸平面會穿過房內），就沿法線挪到離面 ``plane_front`` + 內移距離；否則原樣。"""
    normal = faces.plane_normals[plane]
    height = float(moved @ normal - faces.plane_offsets[plane])
    limit = float(faces.plane_front[plane]) + SPEAKER_WALL_NUDGE_M
    if not -behind_m < height < limit:
        return moved
    projected = moved - height * normal
    hit = locate_on_planes(projected[None, :], np.array([plane], dtype=np.int64), faces, SHELL_GEOMETRY_TOL_M)
    return moved + (limit - height) * normal if hit[0] >= 0 else moved


def _off_the_wall(point: tuple[float, float, float], faces: ShellFaces, weld_m: float) -> tuple[float, float, float]:
    """貼著（或差一點點穿出）外殼或房內造型某一面的點，沿那一面的法線（朝空氣）挪到離面 :data:`SPEAKER_WALL_NUDGE_M`。

    合過面的淺折牆從它最凸出的頂點（``plane_front``）算起，挪完才過得了路徑表的「在房間裡面」。
    匯入准嵌牆喇叭貼在造型表面上（跟貼外殼牆一樣），所以造型的面也照同一個做法挪；不挪就留在造型表面上，
    到聽位的直線被造型自己擋住（#1468 M3）。造型那一面的帶子靠造型那一側只認匯入的焊點距離 ``weld_m``：
    比內移距離還薄的板子，背面用同一條帶寬會抓到貼在正面的喇叭、推到板子另一側（#1468 Fable 複查第 1 條）。"""
    moved = np.asarray(point, dtype=np.float64)
    planes = np.unique(faces.plane_of[:faces.shell_triangles])
    solid_planes = np.unique(faces.plane_of[faces.shell_triangles:])  # 同一個平面只收同一個物件，跟外殼不重疊
    for plane in planes[faces.supporting[planes]]:
        height = float(moved @ faces.plane_normals[plane] - faces.plane_offsets[plane])
        limit = float(faces.plane_front[plane]) + SPEAKER_WALL_NUDGE_M
        if -limit < height < limit:
            moved = moved + (limit - height) * faces.plane_normals[plane]
    # 不是支撐平面的外殼面（凹牆）：帶寬跟支撐平面那一圈一樣，匯入准嵌牆喇叭差一點點穿到牆後（#1468 M2）。
    for plane in planes[~faces.supporting[planes]]:
        moved = _pushed_off(moved, int(plane), faces, float(faces.plane_front[plane]) + SPEAKER_WALL_NUDGE_M)
    for plane in solid_planes:
        moved = _pushed_off(moved, int(plane), faces, weld_m)
    return (float(moved[0]), float(moved[1]), float(moved[2]))


def _db(values: FloatArray | tuple[float, ...]) -> list[float]:
    return [round(float(10.0 * np.log10(max(float(v), 1e-30))), 2) for v in values]


def _speaker(faces: ShellFaces, late: ShellLateGeometry, source: tuple[float, float, float],
             seat: tuple[float, float, float], impedance: Mapping[str, tuple[complex, ...]],
             surfaces: BounceSurfaces, scattering: Mapping[str, tuple[float, ...]], rho_c: float, c: float,
             frequencies: tuple[float, ...]) -> dict[str, object]:
    table = shell_path_table(faces, source, seat, max_order=REFLECTION_ORDER_K, tol_m=SHELL_GEOMETRY_TOL_M)
    prepared = ShellAcoustics(faces, table, late)
    lane = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=c, rho_c_pa_s_per_m=rho_c,
                                      frequencies_hz=frequencies, impedance_by_layer=impedance,
                                      scattering_by_layer=scattering, bounces=surfaces)
    pressure = scattered_path_pressures(prepared=prepared, sound_speed_m_s=c, rho_c_pa_s_per_m=rho_c,
                                        frequencies_hz=frequencies, impedance_by_layer=impedance,
                                        scattering_by_layer=scattering, bounces=surfaces)
    band = (np.asarray(frequencies) >= ECHO_BAND_HZ[0]) & (np.asarray(frequencies) <= ECHO_BAND_HZ[1])
    level = np.mean(np.abs(pressure[:, band]) ** 2, axis=1)
    relative = _db(level / level[0])
    paths = [{"points": _polyline(table, i), "order": int(table.order[i]), "via": _via(table, i),
              "t_ms": round(float(table.dist_m[i] / c * 1000.0), 3), "db": relative[i]}
             for i in range(table.path_count)]
    early = np.asarray(lane.direct_energy) + np.asarray(lane.reflected_energy) + np.asarray(lane.interference_energy)
    return {"paths": paths, "blocked": _blocked(faces, table),
            "energy_db": {"direct": _db(lane.direct_energy), "early": _db(early), "late": _db(lane.late_energy),
                          "total": _db(lane.geometric_energy)}}


def _decay_orders(absorption: FloatArray, layer_areas: FloatArray) -> int:
    alpha = float(layer_areas @ absorption / layer_areas.sum())
    if alpha <= 0.0:
        return DECAY_MAX_ORDERS
    needed = 2.0 * np.log(10.0 ** (-DECAY_FLOOR_DB / 10.0)) / -np.log1p(-min(alpha, 1.0 - 1e-12))
    return int(min(DECAY_MAX_ORDERS, max(12, np.ceil(needed))))


def _decay(late: ShellLateGeometry, impedance: Mapping[str, tuple[complex, ...]], rho_c: float, c: float,
           volume: float) -> dict[str, object]:
    """:data:`DECAY_FREQUENCY_HZ` 那一點的晚期能量逐階到降 60 dB，每一階換成時間：第 k 階 ≈ k × 平均自由路徑 ÷
    聲速；另回 T30 推的殘響時間。``impedance`` 是每個圖層在那一點的阻抗（一格）。"""
    rows = impedance_absorption_rows({name: impedance[name] for name in late.layers}, rho_c)
    absorption = np.asarray([rows[name][0] for name in late.layers], dtype=np.float64)
    orders = _decay_orders(absorption, late.layer_areas())
    band = solve_shell_late_energy_by_order(late, absorption[:, None], (DECAY_FREQUENCY_HZ,), max_order=orders).bands[0]
    energy = np.asarray(band.energy_by_order, dtype=np.float64)
    level = 10.0 * np.log10(np.maximum(energy / energy[0], 1e-30))
    step_ms = 4.0 * volume / float(late.areas.sum()) / c * 1000.0
    times = (np.arange(len(level)) + 1) * step_ms
    end = int(np.argmax(level <= DECAY_FLOOR_DB)) + 1 if bool((level <= DECAY_FLOOR_DB).any()) else len(level)
    keep = np.unique(np.linspace(0, end - 1, min(end, DECAY_MAX_POINTS)).round().astype(np.int64))
    fit = (level <= -5.0) & (level >= -35.0)
    t60 = None
    if int(fit.sum()) >= 2:
        slope = float(np.polyfit(times[fit] / 1000.0, level[fit], 1)[0])
        t60 = round(-60.0 / slope, 2) if slope < 0 else None
    return {"points": [{"t_ms": round(float(times[k]), 2), "db": round(float(level[k]), 2)} for k in keep],
            "t60_s": t60}


def run(snapshot: Mapping[str, object], *, engine_commit: str,
        patch_edge_m: float = SHELL_PATCH_EDGE_M) -> dict[str, object]:
    """``patch_edge_m`` 只給考卷切粗一點省時間，網頁不傳。材料庫的構造材料要雙精度，從 :func:`main` 進來才有。"""
    started = time.monotonic()
    air, _ = product_air_environment()
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    room = read_room_file(Path(str(snapshot["model_path"])), settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    report = check_room_shell(room, settings)
    if not report.ok:
        raise RoomShellHighRefused("模型沒過匯入檢查：" + "；".join(p.text for p in report.problems if p.blocking))
    chosen = snapshot["material_by_layer"]
    if not isinstance(chosen, dict):
        raise RoomShellHighRefused("快照缺每個圖層的材料")
    rho_c, c = air.air_density_kg_m3 * air.sound_speed_m_s, air.sound_speed_m_s
    # 這幾個幾何入口的 ValueError 是給使用者改模型的白話；材料驗證等其餘錯仍由 main 換成通用句。
    try:
        faces = shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)
    except ValueError as exc:
        raise RoomShellHighRefused(str(exc)) from exc
    seat = next(item for item in room.seats if item.kind == MAIN_SEAT)
    positions = [_off_the_wall(speaker.position, faces, settings.weld_m) for speaker in room.speakers]
    for number, position in enumerate(positions, start=1):
        if float(np.linalg.norm(np.subtract(position, seat.position))) < MIN_SPEAKER_SEAT_M:
            raise RoomShellHighRefused(
                f"喇叭 {number} 跟聽位幾乎在同一點（不到 {MIN_SPEAKER_SEAT_M * 100:.0f} 公分），請把其中一個移開")
    frequencies = high_frequencies()
    surfaces = _surfaces(chosen, faces.layers, density=air.air_density_kg_m3, c=c)
    impedance = _impedances(surfaces, frequencies, density=air.air_density_kg_m3, c=c)
    at_decay = _impedances(surfaces, (DECAY_FREQUENCY_HZ,), density=air.air_density_kg_m3, c=c)
    scattering = _scatterings(chosen, faces.layers, frequencies)
    # 先擋掉算不了的（喇叭貼聽位、材料算不出阻抗），再做吃時間的分格與形狀因子。
    try:
        late = shell_late_geometry(faces, patch_edge_m=patch_edge_m, listener=seat.position)
    except ValueError as exc:
        raise RoomShellHighRefused(str(exc)) from exc
    try:
        speakers = [{"label": f"喇叭 {number}{plain_position(speaker)}", "position": list(position),
                     **_speaker(faces, late, position, seat.position, impedance, surfaces, scattering, rho_c, c, frequencies)}
                    for number, (speaker, position) in enumerate(zip(room.speakers, positions, strict=True), start=1)]
    except ValueError as exc:
        raise RoomShellHighRefused(str(exc)) from exc
    order = sorted(faces.layers)
    triangles = {name: np.round(faces.corners[faces.layer_of == faces.layers.index(name)], 4).tolist()
                 for name in order}
    return {"engine_commit": engine_commit, "frequencies_hz": [round(f, 3) for f in frequencies],
            "seat": list(seat.position), "speakers": speakers,
            "decay": _decay(late, at_decay, rho_c, c,
                            _room_volume(room) if late.space_volume_m3 is None else late.space_volume_m3),
            "layers": [{"name": name, "color": layer_color(i)} for i, name in enumerate(order)],
            "triangles": triangles, "solid_layers": sorted({t.layer for solid in room.solids for t in solid.triangles}),
            "hidden_area_m2": round(late.hidden_area_m2, 2),
            "seconds": round(time.monotonic() - started, 1)}


def _keep_trace(out: Path) -> None:
    """沿用低頻的做法：完整追蹤寫進結果旁的記錄檔；磁碟寫不進去仍要讓畫面印出白話。"""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".trace.log").write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    runtime.configure_calculation_jax()  # 構造材料的阻抗要雙精度；子行程是正式入口，開機就固定（同低頻那一支）
    args = _parser().parse_args(argv)
    try:
        snapshot: object = json.loads(args.snapshot.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict):
            raise ValueError("快照不是物件")
        result = run(snapshot, engine_commit=args.engine_commit, patch_edge_m=args.patch_edge_m)
    except (RoomShellHighRefused, RhinoRoomError) as exc:
        # 算不了的原因（模型沒過匯入檢查、喇叭貼著聽位、檔讀不了…）是給人看的那一句：網頁把這裡錯誤輸出的最後幾行原樣顯示，
        # 所以只印那一句、非零離開、不寫結果檔，不帶 Python 的追蹤訊息（逐塊審主線第五步，協調方 12-04 07:29 追加）。
        _keep_trace(args.out)
        sys.stderr.write(f"{exc}\n")
        return 1
    except Exception:
        # 其餘的錯換成通用白話；原文與完整追蹤沿用低頻的做法，寫進結果檔旁的記錄檔。
        _keep_trace(args.out)
        sys.stderr.write(f"{GENERAL_REFUSAL}\n")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False, suffix=".tmp") as handle:
        json.dump(result, handle, ensure_ascii=False)
    Path(handle.name).replace(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
