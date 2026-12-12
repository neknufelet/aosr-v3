"""網頁「自訂房間」那一頁的背景計算（票 #1315）：一份 Rhino 檔加每個圖層的吸音，算模態與主聽位聲壓。

網頁伺服器不切網格、不解方程（gmsh 只能在主執行緒初始化，解一次要幾分鐘），全部交給這個子行程。
輸入是工作管理員封存的一份小 JSON（模型檔路徑、每個圖層選的那一筆材料庫材料，null＝硬牆）；
每一筆照材料庫同一套算法換成這條頻率軸上的垂直入射阻抗（構造逐頻算、不內插）；
輸出一份 JSON：頻率軸、每支喇叭到主聽位的聲壓級、前幾個硬牆模態、網格的剖視圖。

頻率軸就是長方體那一路正式的有限元素軸（20 Hz 起、每八度 24 點、到 300 Hz），網格也照它的
最高頻切。``--max-frequency-hz`` 只給考卷用來切小一點的網格，網頁不傳。
"""
from __future__ import annotations

import argparse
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
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, FEM_LANE_FREQUENCIES_HZ
from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.config.room_shell_import import RoomShellImportSettings, load_room_shell_import_settings
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.dae_room import DaeRoomError
from aosr.geometry.rhino_room import RhinoRoomError
from aosr.geometry.gmsh_signals import keep_signal_handlers
from aosr.geometry.room_files import read_room_file
from aosr.geometry.room_shell import IN_WALL_SPEAKER, MAIN_SEAT, Placement, RoomShell, Vec3, check_room_shell
from aosr.geometry.room_shell_mesh import ShellMesh, generate_room_shell_mesh
from aosr.geometry.shell_faces import shell_faces
from aosr.materials.library import LibraryEntry, preview_material
from aosr.physics.fem_shell import ShellOperators, _probe, assemble_shell_operators, rigid_mode_frequencies, solve_shell_responses
from aosr.physics.layer_impedance import normal_impedance
from aosr.reporting.room_shell_high_run import _off_the_wall
from aosr.reporting.room_shell_picture import cutaway_svg
from pydantic import TypeAdapter

MODE_COUNT = 16
ELEMENTS_PER_WAVELENGTH = 6
MESH_RANDOM_SEED = 1
_ENTRY: TypeAdapter[LibraryEntry] = TypeAdapter(LibraryEntry)
# 不是我們寫給人看的那幾句（程式庫丟的英文、程式自己的核對）時，錯誤輸出印的那一句。
GENERAL_REFUSAL = "低頻這一跑沒算成，房間模型可能有地方不對，請檢查後重新匯入"
# 解方程的 PARDISO 吃 32 位元索引（同 src/aosr/physics/fem_shell.py 的 _Pattern 那一關；那支在物理身分閉包裡，不在那裡加專用類別，
# 這裡先用同一個上限自己量，量到就講白話，不比對它丟的英文字句）。網頁上沒有可以調粗網格的設定，改法只能是簡化模型。
_PARDISO_INDEX_LIMIT = np.iinfo(np.int32).max
TOO_BIG_REFUSAL = ("這個房間對低頻計算太大了（網格照房間大小與造型細節切，這一頁沒有可以調粗的設定）；"
                   "請在 Rhino 裡拿掉不需要的小造型、簡化模型後重新上傳")


class RoomShellRefused(ValueError):
    """這一跑不算的原因，是寫給人看、使用者照著改得了的那一句白話：:func:`main` 照原樣印到錯誤輸出（網頁把它最後幾行
    原樣顯示，src/aosr/gui/room_model.py 的 job）。其餘的錯一律換成 :data:`GENERAL_REFUSAL`，不靠比對字句分。"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aosr.reporting.room_shell_run")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine-commit", required=True)
    parser.add_argument("--capabilities", type=Path, required=True)
    parser.add_argument("--max-frequency-hz", type=float, default=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)
    return parser


def _air_side(mesh: ShellMesh) -> NDArray[np.float64]:
    """每個邊界三角形朝空氣（朝自己那顆四面體）的法線。"""
    opposite: dict[tuple[int, ...], int] = {}
    for tet in mesh.tetrahedra:
        for k in range(4):
            opposite[tuple(sorted(int(v) for j, v in enumerate(tet) if j != k))] = int(tet[k])
    corners = mesh.nodes[mesh.boundary_triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    inner = np.array([mesh.nodes[opposite[tuple(sorted(int(v) for v in row))]] for row in mesh.boundary_triangles])
    flip = np.einsum("ij,ij->i", normals, inner - corners[:, 0]) < 0
    normals[flip] *= -1.0
    return normals


def _source_point(speaker: Placement, operators: ShellOperators, room: RoomShell,
                  settings: RoomShellImportSettings) -> Vec3:
    """聲源放哪裡：嵌牆喇叭在匯入容差內可以差一點點穿到牆後（匯入照收），網格在那裡取不到值；只有這種才沿那一面的法線
    挪到空氣側，挪法同高音那一支（:func:`aosr.reporting.room_shell_high_run._off_the_wall`）。網格取得到值的照原座標，
    算過的結果不變（逐塊審主線第五步 Astra 5c 5-10：修前整份工作丟「Point is outside of the mesh」失敗）。"""
    if speaker.kind != IN_WALL_SPEAKER:
        return speaker.position
    try:
        _probe(operators, speaker.position)
    except ValueError:
        faces = shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M)
        return _off_the_wall(speaker.position, faces, settings.weld_m)
    return speaker.position


def _refuse_too_big(operators: ShellOperators) -> None:
    """系統矩陣的非零位置（剛度、質量、各圖層的聯集，同 fem_shell 的 _Pattern）超過 PARDISO 索引上限就先擋。"""
    union = abs(operators.stiffness) + abs(operators.mass)
    for name in sorted(operators.layer_mass):
        union = union + abs(operators.layer_mass[name])
    if union.nnz >= _PARDISO_INDEX_LIMIT:
        raise RoomShellRefused(TOO_BIG_REFUSAL)


def run(snapshot: Mapping[str, object], *, max_frequency_hz: float, engine_commit: str) -> dict[str, object]:
    started = time.monotonic()
    air, _ = product_air_environment()  # 自訂房間沒有場景，用產品標準空氣（跟材料頁同一支）
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    room = read_room_file(Path(str(snapshot["model_path"])), settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    report = check_room_shell(room, settings)
    if not report.ok:
        raise RoomShellRefused("模型沒過匯入檢查：" + "；".join(p.text for p in report.problems if p.blocking))
    chosen = snapshot["material_by_layer"]
    if not isinstance(chosen, dict):
        raise RoomShellRefused("快照缺每個圖層的材料")
    # 喇叭貼著主聽位：低頻照算只會得到一條跟著網格漂的假曲線。照高音那一支同一條界線拒算、點名喇叭，切網格之前就擋
    # （逐塊審主線第五步 agy R2-04）。
    from aosr.reporting.room_shell_high_run import MIN_SPEAKER_SEAT_M
    main_seat = next(item for item in room.seats if item.kind == MAIN_SEAT).position
    for number, speaker in enumerate(room.speakers, start=1):
        if float(np.linalg.norm(np.subtract(speaker.position, main_seat))) < MIN_SPEAKER_SEAT_M:
            raise RoomShellRefused(f"喇叭 {number} 跟聽位幾乎在同一點（不到 {MIN_SPEAKER_SEAT_M * 100:.0f} 公分），請把其中一個移開")
    try:
        with keep_signal_handlers():
            mesh = generate_room_shell_mesh(room, weld_m=settings.weld_m, max_frequency_hz=max_frequency_hz,
                                            elements_per_wavelength=ELEMENTS_PER_WAVELENGTH,
                                            sound_speed_m_s=air.sound_speed_m_s, random_seed=MESH_RANDOM_SEED)
    except ValueError as exc:
        # 切網格那一支自己只丟一種 ValueError（空氣體積對不上：造型重疊、套在一起或貼著外殼），是白話、講得出怎麼改。
        # 那一支在物理身分閉包裡，不在那裡加專用類別，在這裡照呼叫的地方轉。
        raise RoomShellRefused(str(exc)) from exc
    operators = assemble_shell_operators(mesh)
    _refuse_too_big(operators)
    modes = rigid_mode_frequencies(operators, count=MODE_COUNT, sound_speed_m_s=air.sound_speed_m_s)
    frequencies = tuple(f for f in FEM_LANE_FREQUENCIES_HZ if f <= max_frequency_hz)
    impedances: dict[str, float | None | tuple[complex, ...]] = {}
    for name in mesh.layer_names:
        document = chosen.get(name)
        if document is None:
            impedances[name] = None
            continue
        material = preview_material(_ENTRY.validate_python(document))
        try:
            impedances[name], _ = normal_impedance(material, frequencies, density_kg_m3=air.air_density_kg_m3,
                                                   sound_speed_m_s=air.sound_speed_m_s)
        except ValueError as exc:
            raise RoomShellRefused(f"圖層 {name}：{exc}") from exc
    seat = next(item for item in room.seats if item.kind == MAIN_SEAT)
    curves = []
    for number, speaker in enumerate(room.speakers, start=1):
        pressure = solve_shell_responses(operators, layer_impedances=impedances, source=_source_point(speaker, operators, room, settings),
                                         receivers=[seat.position], frequencies_hz=frequencies,
                                         density_kg_m3=air.air_density_kg_m3,
                                         sound_speed_m_s=air.sound_speed_m_s)[:, 0]
        level = 20.0 * np.log10(np.abs(pressure) / air.ref_pressure_pa)
        # 聲壓算出零或不是有限數：不寫成 -Infinity／NaN 的「做完」（逐塊審主線第五步 agy R2-03：修前照寫、離開碼 0，
        # 網頁讀那一份時轉不成 JSON 變 404，快取又一直重用它）。
        if not np.all(np.isfinite(level)):
            raise RoomShellRefused(f"喇叭 {number} 到主聽位的聲壓有頻點算出零或不是有限的數，這一份不寫出結果")
        curves.append({"label": f"喇叭 {number}（{speaker.kind}）", "spl_db": [round(float(v), 2) for v in level]})
    # 圖層顏色照名字排序的位置配，跟網頁上傳時那張模型圖、圖層清單同一套顏色。
    order = sorted(mesh.layer_names)
    colors = np.array([order.index(name) for name in mesh.layer_names], dtype=np.int64)[mesh.boundary_layers]
    return {"engine_commit": engine_commit, "frequencies_hz": [round(f, 3) for f in frequencies],
            "modes_hz": [round(float(f), 2) for f in modes[1:]], "curves": curves,
            "mesh": {"nodes": len(mesh.nodes), "tetrahedra": len(mesh.tetrahedra),
                     "max_frequency_hz": max_frequency_hz, "volume_m3": round(mesh.volume_m3(), 3)},
            "mesh_svg": cutaway_svg(mesh.nodes[mesh.boundary_triangles], _air_side(mesh), [int(v) for v in colors]),
            "layer_names": order, "seconds": round(time.monotonic() - started, 1)}


# 記憶體不夠（MemoryError）時印的那一句：網頁上沒有調粗網格的設定，做得到的是讓出記憶體或簡化模型。
MEMORY_REFUSAL = ("這台電腦記憶體不夠算這一跑：先等別頁正在跑的計算算完、或把它停掉，再按一次「算低頻」；"
                  "還是不夠就在 Rhino 裡拿掉不需要的小造型、簡化模型後重新上傳")


def _keep_trace(out: Path) -> None:
    """沒算成時，完整的追蹤訊息（含程式庫的英文原文）寫進結果檔旁的 ``<結果檔同名>.trace.log``，給助理查錯；
    錯誤輸出只留給畫面的那一句（網頁把錯誤輸出最後幾行原樣顯示），以前寫在 runs/<代號>.stderr 的查錯資訊改住這裡。
    寫不進去（磁碟滿、沒權限）就算了：畫面那一句照樣要印。"""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".trace.log").write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    runtime.configure_calculation_jax()  # 構造材料的阻抗要雙精度；子行程是正式入口，開機就固定
    args = _parser().parse_args(argv)
    try:
        snapshot: object = json.loads(args.snapshot.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict):
            raise ValueError("快照不是物件")
        from aosr.reporting.fem_devices import in_process_fem_compute, prepare_fem_device
        prepare_fem_device()
        line = in_process_fem_compute("room_model_fem")  # 父行程（網頁）寫了裝置才報，#1639
        # 聲壓是零時取對數，numpy 會往錯誤輸出多印兩行警告；那種結果由 run 自己核出來、講成白話，警告不另外印。
        with np.errstate(divide="ignore"):
            result = run(snapshot, max_frequency_hz=args.max_frequency_hz, engine_commit=args.engine_commit)
        if line is not None:
            result["fem_device"] = runtime.fem_compute().device
    except (RoomShellRefused, RhinoRoomError, DaeRoomError) as exc:
        # 算不了的原因（模型沒過匯入檢查、喇叭貼著聽位、聲壓不是有限數、檔讀不了…）是給人看的那一句：網頁把這裡錯誤輸出的
        # 最後幾行原樣顯示（src/aosr/gui/room_model.py 的 job），所以只印那一句、非零離開、不寫結果檔，不帶 Python 的追蹤訊息
        # （逐塊審主線第五步 R2-03、R2-04 協調方追加）。這是命令列給人看的輸出那一層。
        _keep_trace(args.out)
        sys.stderr.write(f"{exc}\n")
        return 1
    except MemoryError:
        _keep_trace(args.out)
        sys.stderr.write(f"{MEMORY_REFUSAL}\n")
        return 1
    except Exception:
        # 其餘的錯（程式庫丟的英文、程式自己的核對）使用者看不懂也改不了：換成一句通用的白話；原文寫進追蹤記錄檔。
        _keep_trace(args.out)
        sys.stderr.write(f"{GENERAL_REFUSAL}\n")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False, suffix=".tmp") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)
    Path(handle.name).replace(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
