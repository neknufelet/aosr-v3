"""每一區怎麼做的設計設定（#1083）：固定這一組材料／保留原牆／交給搜尋。

跟方案分開存在 ``data_dir/designs/<方案代號>.json``：方案檔格式不動（計算照舊只讀方案），
這一份給網頁畫立面圖、之後網頁開第三階段用。沒有列到的區一律當「固定」，也就是方案裡寫的那一組材料。

區用代號當鍵：矩形分區用它自己的代號，整面一區的牆用保留字 ``whole_wall``。自動補滿的代號
（``auto1``…）每次補滿都會重編，補滿後要重存這一份；寫入時對不上方案的牆或區一律拒收，
讀出時方案已經改過、對不上的就照實列出來，不靜默丟掉也不當錯誤擋住整頁。

設計設定不能比方案多活：沒有方案檔就不准寫；封存、還原跟著方案整包一起搬（見 ``scheme_archive``）。

``original_scheme_id``（選填）：這份設計是從哪一份方案切出來的。結果頁「改善多少」的原牆基準照它那一份的材料
鋪到這一套切法（見 ``zone_result``）；沒填就拆掉每一區加貼的層。寫入時那份方案要在、而且不能是自己。
這一格是人指的還是放進 04 時程式替它指的，另外記（:func:`record_relatives`，#2260），不看名字猜；兩份都跟著方案封存、還原。

深度上限三層（#1082 段 1-4，全部選填、單位公尺、都要大於 0）：``room_max_depth_m`` 房間預設、``wall_max_depth_m``
每面牆、``ZoneDesign.max_depth_m`` 每一區。一區實際的上限取三層裡最小的那一個，並記得是哪一層擋的
（``zone_limits.depth_cap``）。沒給的格子存檔時不寫（舊設計設定逐位不變）。
網頁只剩每一區那一格（老闆 11-29「等於有三個地方寫厚度？」）：讀設計設定時把房間、每面牆兩層折進每一區（:func:`fold_depths`，
取小、一區不漏），網頁存回去就只剩每一區；檔案與命令列照舊收三層。

``left_right_symmetry``（#1206，選填）：左右對稱的開關，只存「關」（``off``）；缺這一格就是開，配對怎麼算在 ``zone_symmetry``。

``ZoneDesign.ranges``（#1199，選填、只給交給搜尋的區）：這一區替某幾種可最佳化材料自己定的可調範圍（材料代號 →
棉厚下上、空腔下上，:class:`~aosr.gradient.depth_fit.ZoneRange`）。這裡只守形狀；只准收窄、棉厚要是產品厚度、
收窄後放不放得下，對材料庫核（``zone_limits`` 標紅、開跑計畫照擋）。沒給的區存檔時不寫（舊設計設定逐位不變）。

``ZoneDesign.backing_entry``／``backing_wall``（#1330，選填、只給交給搜尋的區、兩格同有同無）：這一區背後換成材料庫的哪一筆
固定材料（例如 VPR 鋼板共振吸音，固定不調、只當背牆），程式只調它前面的層；方案那一區放的就是那一筆整塊材料。
``backing_wall`` 是換上去之前的原牆（換回「原牆」就放回它，沒指原方案時唯一找得回原牆的地方）。
「最深」照樣從原牆往房間量：搜尋前層的上限＝最深 − 背後那一筆的總深（``zone_limits.front_cap``）。
``backing_scattering``（選填、只跟著前兩格）：換上去之前這一區自己帶的散射係數；換回原牆時連它一起放回（Astra 往前補審
#1185 r2-N2：修前只記材料，使用者填的逐區散射換回來就只剩整面預設）。
"""
from __future__ import annotations

import base64
import errno
import fcntl
import json
import logging
import os
import re
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import ErrorDetails
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.gradient.depth_fit import ZoneRange
from aosr.gui.file_version import STALE_WORDS, file_version, stale
from aosr.gui.opening_contract import LibraryId, OpeningZone
from aosr.gui.problem_text import checked_scheme
from aosr.gui.proc_locks import has_flock, read_proc_locks
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_plan import CornerName, ordered_corner_zones
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme

_LOG = logging.getLogger(__name__)
# 存檔失敗時給人看的原因（審查 A-4 L1）：原始錯誤是英文、帶伺服器上的路徑，只進日誌；沒列的一律「寫檔失敗」。
# 一起存（scheme_store）與單獨存做法共用這一套。
_PLAIN_REASONS = {errno.ENOSPC: "磁碟滿了", errno.EACCES: "沒有寫入權限", errno.EPERM: "沒有寫入權限"}
WHOLE_WALL_KEY = "whole_wall"
WallName = Literal["floor", "ceiling", "x0", "xL", "y0", "yL"]
Depth = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,199}\Z")
ZoneMode = Literal["fixed", "keep_original", "search"]
MODE_WORDS: dict[str, str] = {"fixed": "固定這一組材料", "keep_original": "保留原牆", "search": "交給搜尋"}
DEFAULT_MODE: ZoneMode = "fixed"


class ZoneDesign(BaseModel):
    """一區的做法、准用清單與這一區自己的深度上限。

    ``allowed``（#1082 段 2-3b，選填、只給交給搜尋的區）：這一區准用的材料代號（材料庫的代號：可最佳化材料、固定材料）
    或 ``none``（不貼、保留原牆）。搜尋換樣板只換到清單裡的，起點也要在清單裡；沒給照舊換全部家族與不貼。
    沒給的區存檔時不寫這一格（舊設計設定逐位不變）。
    ``picked_entry`` 只給固定區，記下指定的剛背或空氣背構造代號；沒給就沿用原牆比對。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: ZoneMode
    picked_entry: LibraryId | None = Field(default=None, exclude_if=lambda value: value is None)
    allowed: tuple[LibraryId, ...] | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None)
    # 這一區自己的深度上限（公尺；#1082 段 1-4）：固定區比貼上去的總深、搜尋區當搜尋的上限；保留原牆的區不加層、管不到。
    max_depth_m: Depth | None = Field(default=None, exclude_if=lambda value: value is None)
    # 這一區自己的可調範圍（#1199）：可最佳化材料代號 → 範圍；只給交給搜尋的區，准用清單有寫時代號要在清單裡。
    ranges: dict[LibraryId, ZoneRange] | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None)
    # 背後換成材料庫的哪一筆、換之前的原牆（#1330）：只給交給搜尋的區，兩格同有同無。
    backing_entry: LibraryId | None = Field(default=None, exclude_if=lambda value: value is None)
    backing_wall: SurfaceMaterial | None = Field(default=None, exclude_if=lambda value: value is None)
    backing_scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)
    # 這一區（或貼層背後）那一塊是材料庫哪一筆直接取代牆面的（固定阻抗、實測表；#1109 r1-1）：記著才認得出它不是原牆，
    # 那一筆後來刪了或改了說明也一樣。哪一種做法都可以帶（交給搜尋、不貼時那一塊照樣在）。
    replaced_entry: LibraryId | None = Field(default=None, exclude_if=lambda value: value is None)
    # 這一區貼在原牆上時，貼上去之前原牆自己帶的散射係數：方案那一區朝房間的是貼的那一筆的散射，拆掉貼層、原牆基準
    # 都照這一份放回（Astra 補審 #1109 r2-N2：修前沒地方記，拆掉就掉回整面預設）。
    mounted_wall_scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)
    # 這一區的層就是原牆、只換了散射（選的那一筆層跟原牆一樣，逐塊審主線第五步 agy 5B-02 與複審 H2）：原牆自己的散射照上一格，
    # 上一格沒有就是原牆沒帶，不拿方案那一區現在帶的（那是選的那一筆的）。
    kept_wall: bool = Field(default=False, exclude_if=lambda value: not value)
    # 這一區是門窗開口（#1979）：選了哪一種可拆處置、處置之前是哪一片門窗、准當活動板的構造、有沒有解鎖封窗。
    # 沒給的區照材料認門窗、照樣預設鎖（``opening_lock``）；哪一種做法都可以帶。
    opening: OpeningZone | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _fields_for_mode(self) -> Self:
        if self.mode != "fixed" and "picked_entry" in self.model_fields_set:
            raise ValueError("選的構造只給指定材料的區")
        if (self.backing_entry is None) != (self.backing_wall is None):
            raise ValueError("背後那一筆與換之前的原牆要一起給")
        if self.backing_scattering is not None and self.backing_entry is None:
            raise ValueError("換之前的散射係數只跟著背後那一筆")
        if self.backing_entry is not None and self.mode != "search":
            raise ValueError(f"背後換材料只給最佳化材料的區，這一區是「{MODE_WORDS[self.mode]}」")
        if isinstance(self.backing_wall, MountedOnWall):
            raise ValueError("換之前的原牆不能是貼在牆上的構造")
        if self.allowed is not None:
            if self.mode != "search":
                raise ValueError(f"准用清單只給交給搜尋的區，這一區是「{MODE_WORDS[self.mode]}」")
            if len(set(self.allowed)) != len(self.allowed):
                raise ValueError(f"准用清單有重複：{list(self.allowed)}")
        if self.ranges is not None:
            if self.mode != "search":
                raise ValueError(f"可調範圍只給交給搜尋的區，這一區是「{MODE_WORDS[self.mode]}」")
            if "none" in self.ranges:
                raise ValueError("可調範圍只給可最佳化材料，「不貼」（none）沒有範圍")
            missing = [code for code in self.ranges if self.allowed is not None and code not in self.allowed]
            if missing:
                raise ValueError(f"可調範圍的材料 {missing} 不在這一區的准用清單 {list(self.allowed or ())} 裡")
        return self


_DEPTH_FIELDS = ("room_max_depth_m", "wall_max_depth_m", "max_depth_m")
DEPTH_FORMAT_WORDS = "深度上限要填大於 0 的數字"
_FIELD_WORDS = {
    "mode": "做法", "picked_entry": "選的構造", "allowed": "准用清單", "ranges": "可調範圍", "backing_entry": "背後那一筆",
    "backing_wall": "背後換之前的原牆", "backing_scattering": "換之前的散射係數", "replaced_entry": "取代牆面的那一筆",
    "mounted_wall_scattering": "原牆自己的散射係數", "opening": "門窗紀錄", "left_right_symmetry": "左右對稱",
    "picked_corners": "挑的斜牆角", "original_scheme_id": "原方案", "scheme_id": "方案代號", "zones": "每一區的做法",
    "schema_version": "格式版本", "treatment": "處置", "kind": "種類", "original": "處置之前的門窗",
    "original_scattering": "處置之前的散射係數", "panels": "活動板的構造", "door_faces": "門面貼棉的構造",
    "unlocked": "解鎖", "panel_entry": "吸音構造"}


def own_reason(error: ErrorDetails) -> str | None:
    """格式檢查自己寫的那一句白話（``raise ValueError``）；檢查器內建的英文句子回 None。"""
    return str(error.get("ctx", {}).get("error", "")) or None if error["type"] == "value_error" else None


def _field_reason(error: ErrorDetails, place: Callable[[str, str], str]) -> str:
    """一處格式錯：哪一區、哪一格、為什麼。"""
    loc = [str(part) for part in error["loc"]]
    if any(part in _DEPTH_FIELDS for part in loc):
        return DEPTH_FORMAT_WORDS
    if error["type"] == "json_invalid":
        return "檔案內容讀不出來（不是完整的 JSON）"
    zoned = len(loc) >= 3 and loc[0] == "zones"
    where, fields = (place(loc[1], loc[2]), loc[3:]) if zoned else ("", loc)
    reason = own_reason(error)
    if reason is None:
        # 門窗紀錄再往下講一層；其餘只講到那一格，不印材料聯合型別的內部分支。
        named = fields[:2] if fields[:1] == ["opening"] else fields[:1]
        cell = "的".join(f"「{_FIELD_WORDS.get(name, name)}」" for name in named) or "整份內容"
        wrong = f"{cell}填的內容不對"
        # 錯在那一格更裡面的（例如材料自己缺一格）不說成整格沒填。
        reason = wrong if len(fields) > len(named) else {
            "extra_forbidden": f"有不認識的一格{cell}", "missing": f"{cell}沒有填"}.get(error["type"], wrong)
    return f"{where}：{reason}" if where else reason


def design_format_words(exc: ValidationError, *, place: Callable[[str, str], str] = lambda wall, key: f"{wall} 分區 {key}",
                        depth: bool = True) -> str:
    """設計設定格式不對的那一句：幾處、每一處是哪一格、為什麼（#1985：修前一律說成深度上限沒填好，或把英文原文整段印出來）。
    ``place`` 是一區怎麼叫；``depth=False`` 不另講深度上限那一句（單獨存做法的回覆照舊只講幾處）。"""
    reasons = list(dict.fromkeys(_field_reason(error, place) for error in exc.errors(include_url=False)))
    shown = [reason for reason in reasons if depth or reason != DEPTH_FORMAT_WORDS]
    return f"設計設定格式不對：{exc.error_count()} 處" + (f"（{'；'.join(shown)}）" if shown else "")


class DesignSettings(BaseModel):
    """一份方案的設計設定：牆 → 區代號 → 做法。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["aosr.zone_design.v1"] = "aosr.zone_design.v1"
    scheme_id: str
    zones: dict[str, dict[str, ZoneDesign]] = Field(default_factory=dict)
    original_scheme_id: str | None = Field(default=None, pattern="^" + NAME.pattern.removesuffix(r"\Z") + "$")
    room_max_depth_m: Depth | None = Field(default=None, exclude_if=lambda value: value is None)
    wall_max_depth_m: dict[WallName, Depth] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 左右對稱的開關（#1206）：只存「關」。缺這一格就是開（``zone_symmetry.symmetry_on``），開著時存檔不寫（舊設計設定逐位不變）。
    left_right_symmetry: Literal["off"] | None = Field(default=None, exclude_if=lambda value: value is None)
    # 使用者自己挑了材質的斜牆角（#1446）：缺這一格（None，舊檔）時方案現有 corner_materials 一律當挑的；
    # 給了這一格時只有列在裡面的算挑的，其餘角每次都照側牆現在的 01 一般底材重算。沒給就不寫（舊設計設定逐位不變）。
    picked_corners: tuple[CornerName, ...] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _unique_picked_corners(self) -> Self:
        if self.picked_corners is not None and len(set(self.picked_corners)) != len(self.picked_corners):
            raise ValueError(f"挑的斜牆角有重複：{list(self.picked_corners)}")
        return self


def opening_records(value: object) -> dict[str, dict[str, OpeningZone]]:
    """一份設計設定（草稿的 JSON 或已驗過的）裡每一區的門窗紀錄（牆 → 區代號）；沒給或格式不對回空的，那件事限制檢查自己會講。"""
    if value is None:
        return {}
    try:
        settings = DesignSettings.model_validate(value)
    except ValidationError:
        return {}
    return {wall: {key: item.opening for key, item in items.items() if item.opening is not None} for wall, items in settings.zones.items()}


def design_relative(scheme_id: str) -> Path:
    return Path("designs") / f"{scheme_id}.json"


def places_relative(scheme_id: str) -> Path:
    """存設計設定那一刻每一個矩形分區在牆上的位置（u、v 起迄公尺），跟設計設定檔分開存：設計設定檔格式與位元組不動。

    自動補滿的代號（auto1…）每次重切都重編，同名的區可能已經換到牆上別處；方案存了、設計設定還沒跟著重存（或第二步失敗）時，
    照名字會把舊做法套到位置完全不同的那一區（Astra 補審 #1087，第十二批第 16 條）。沒有這一份（舊資料）就不核。"""
    return Path("designs") / "places" / f"{scheme_id}.json"


Places = dict[str, dict[str, list[list[float]]]]


def zone_places(scheme: Scheme) -> Places:
    """方案每一面牆每一個矩形分區的位置；整面一區的牆沒有位置。切了分區的斜牆（#2026 第三棒）接在後面，鍵是角名。"""
    zones_by_wall = scheme.scene.surface_zones_by_wall or {}
    return {**{wall: {zone.id: [list(zone.u_m), list(zone.v_m)] for zone in zones if isinstance(zone, RectangleZone)}
               for wall, zones in zones_by_wall.items()},
            **{corner: {zone.id: [list(zone.u_m), list(zone.v_m)] for zone in zones}
               for corner, zones in corner_zone_cells(scheme)}}


def corner_zone_cells(scheme: Scheme) -> tuple[tuple[str, tuple[RectangleZone, ...]], ...]:
    """方案裡切了分區的斜牆（角照 CORNERS、區照方案）；沒有平面或都沒切是空的。"""
    plan = scheme.scene.plan
    return () if plan is None else tuple((str(corner), cells) for corner, cells in ordered_corner_zones(plan.corner_zones))


def read_places(data_dir: Path, scheme_id: str) -> Places | None:
    path = data_dir / places_relative(scheme_id)
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return {str(wall): {str(key): [[float(a), float(b)] for a, b in place] for key, place in zones.items()}
                for wall, zones in loaded.items()}
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"分區位置檔 {places_relative(scheme_id).as_posix()} 讀不出來；請助理檢查") from exc


def moved_zones(settings: DesignSettings, scheme: Scheme, places: Places | None) -> list[tuple[str, str]]:
    """設計設定寫了做法、而且存的時候位置跟方案現在不同的那幾區（牆、區代號）：重新切過區，做法不套到現在這一區。

    整面一區（保留字 ``whole_wall``）在位置紀錄裡沒有位置：存的時候是整面、現在是一塊代號剛好也叫 whole_wall 的矩形（或反過來），
    也算移過（第五步 5b 5-13：修前兩邊都要有位置才比，整面的做法照名字套到那一小塊）。存的時候整面跟矩形一樣都核過對得上方案，
    所以紀錄裡沒有 whole_wall 那一格就是當時是整面。"""
    if places is None:
        return []
    now = zone_places(scheme)

    def moved(wall: str, zone_id: str) -> bool:
        then, current = places.get(wall, {}).get(zone_id), now.get(wall, {}).get(zone_id)
        if zone_id == WHOLE_WALL_KEY:
            return then != current
        return then is not None and current is not None and then != current

    return [(wall, zone_id) for wall, zones in settings.zones.items() for zone_id in zones if moved(wall, zone_id)]


# 讀做法時分區位置檔壞了，回給網頁的那一句（網頁照「設計設定有幾條對不上」那一行一樣寫在清單上方）。
PLACES_BROKEN_WORDS = "位置檔壞了，存一次就會重建"


def places_or_broken(data_dir: Path, scheme_id: str) -> tuple[Places | None, bool]:
    """讀做法、存做法前都用這一支：分區位置檔壞了（讀不出來）就當成沒有位置紀錄照讀、回 True，不回 400 把人卡住（協調方 12-04）。
    不動檔：壞檔的備份與重建留給存檔（:func:`set_aside_broken_places`，寫完「換到一半」紀錄之後才叫）。"""
    try:
        return read_places(data_dir, scheme_id), False
    except ValueError as exc:
        _LOG.warning("讀分區位置檔時%s；當成沒有位置紀錄", exc)
        return None, True


def set_aside_broken_places(data_dir: Path, scheme_id: str) -> str:
    """壞掉的分區位置檔在同一個資料夾改名留著（後綴 .broken-<時間>），回一句白話。

    呼叫的人要在寫完「換到一半」紀錄之後才叫：紀錄記到壞檔原本的位元組，後面換檔失敗才放得回去（第四輪第 4 條：修前改名在寫紀錄之前，
    失敗時位置檔已經被移走，回的卻是「兩份都還是原本的」，位置檔不見後「移過的區」那道檢查也會跳過）。
    改名自己失敗時回白話原因，不帶伺服器上的路徑。"""
    path = data_dir / places_relative(scheme_id)
    backup = path.with_name(f"{path.name}.broken-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}")
    try:
        path.replace(backup)
    except OSError as exc:
        _LOG.warning("分區位置檔 %s 改名留著失敗：%s", path, exc)
        raise OSError(f"壞掉的分區位置檔沒辦法改名留著（{plain_reason(exc)}），這一次沒有存") from exc
    _LOG.warning("分區位置檔 %s 讀不出來，改名留著（%s），照現在的方案重建", path, backup.name)
    return f"分區位置檔壞了，已經照現在的方案重建；壞掉的那份另存成 {backup.relative_to(data_dir).as_posix()}"


def moved_text(wall: str, zone_id: str, *, display: str | None = None) -> str:
    name = display if display is not None else f"{wall} 分區 {zone_id}"
    return f"設計設定的 {name} 是在牆上另一個位置存的（重新切過區），做法不套到現在這一區"


def without_zones(settings: DesignSettings, dropped: list[tuple[str, str]]) -> DesignSettings:
    """拿掉這幾區的做法（那幾區回到預設的固定）：網頁拿到的就沒有它們，下一次存檔才不會把舊做法連同新位置一起存回去。"""
    # 拿空的牆照樣留著（不收掉那一格）：只剩那一區的設計設定，網頁才會認得「有存過」、下一次照樣送出去蓋掉舊檔與舊位置。
    if not dropped:
        return settings
    gone = set(dropped)
    zones = {wall: {key: item for key, item in items.items() if (wall, key) not in gone} for wall, items in settings.zones.items()}
    return settings.model_copy(update={"zones": zones})


def zone_keys(scheme: Scheme) -> dict[str, list[str]]:
    """方案每一面牆的區代號，順序同方案；整面一區的牆只有一個保留字。

    六面都是整面固定阻抗的方案存檔時會折回六個數字（沒有分區清單），那六面也各算整面一區。
    """
    zones_by_wall = scheme.scene.surface_zones_by_wall
    # 切了分區的斜牆（#2026 第三棒）每一區也是一區，鍵是角名、區代號照方案，接在六面後面（同 ``scheme_patch_keys``）。
    corners = {corner: [zone.id for zone in zones] for corner, zones in corner_zone_cells(scheme)}
    if zones_by_wall is None:
        return {**{wall: [WHOLE_WALL_KEY] for wall in scheme.scene.impedance_pa_s_per_m_by_wall or {}}, **corners}
    return {**{wall: [zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY for zone in zones]
               for wall, zones in zones_by_wall.items()}, **corners}


def mismatches(settings: DesignSettings, scheme: Scheme, *, face_name: Callable[[str], str] | None = None) -> list[str]:
    """設定裡對不上方案的牆或區，白話一條一句。"""
    keys = zone_keys(scheme)
    problems = [(f"設計設定給了 {wall} 這面牆的深度上限，方案裡沒有這面牆" if face_name is None
                 else f"設計設定給了{face_name(wall)}的深度上限，方案裡已經沒有這一面")
                for wall in settings.wall_max_depth_m if wall not in keys]
    for wall, zones in settings.zones.items():
        if wall not in keys:
            problems.append(f"設計設定的牆 {wall} 方案裡沒有" if face_name is None
                            else f"設計設定用了{face_name(wall)}，方案裡已經沒有這一面")
            continue
        problems.extend((f"設計設定的 {wall} 分區 {zone_id} 方案裡沒有" if face_name is None
                         else f"{face_name(wall)}有一個舊分塊，方案裡已經沒有") for zone_id in zones if zone_id not in keys[wall])
    return problems


def _display_design_problems(settings: DesignSettings, scheme: Scheme, moved: list[tuple[str, str]]) -> list[str]:
    from aosr.gui.zone_block_names import block_name, face_labels

    document = scheme.model_dump(mode="json")
    faces = face_labels(document, scheme.scene.room_m)

    def name(wall: str) -> str:
        face = faces.get(wall)
        return f"{face['letter']} {face['name']}" if face is not None else "一個舊面"

    return [*mismatches(settings, scheme, face_name=name),
            *(moved_text(wall, key, display=block_name(document, faces, wall, key)) for wall, key in moved)]


def effective_modes(settings: DesignSettings | None, scheme: Scheme) -> dict[str, dict[str, ZoneMode]]:
    """方案每一區實際的做法：設定有寫就照寫，沒寫就固定；對不上的那幾條不算進來。"""
    listed = settings.zones if settings is not None else {}
    return {wall: {key: listed.get(wall, {}).get(key, ZoneDesign(mode=DEFAULT_MODE)).mode for key in keys}
            for wall, keys in zone_keys(scheme).items()}


def fold_depths(settings: DesignSettings, scheme: Scheme) -> DesignSettings:
    """房間預設、每面牆兩層深度上限折進方案的每一區（跟原本的那一格取小），兩層清掉；每一區實際的上限跟折之前一樣。

    沒列到的區（當「固定」）也補一筆帶上限的「固定」，保留原牆的區也帶：之後改成別的做法，上限跟以前一樣還在。
    兩層都沒寫就原樣回（舊設計設定逐位不變）。對不上方案的牆那一格沒有區可折，跟著清掉（讀出時本來就列在對不上那幾條）。"""
    if settings.room_max_depth_m is None and not settings.wall_max_depth_m:
        return settings
    zones = {wall: dict(items) for wall, items in settings.zones.items()}
    by_wall: dict[str, float] = {str(wall): depth for wall, depth in settings.wall_max_depth_m.items()}
    for wall, keys in zone_keys(scheme).items():
        outer = [value for value in (by_wall.get(wall), settings.room_max_depth_m) if value is not None]
        if not outer:
            continue
        for key in keys:
            item = zones.get(wall, {}).get(key) or ZoneDesign(mode=DEFAULT_MODE)
            own = [] if item.max_depth_m is None else [item.max_depth_m]
            zones.setdefault(wall, {})[key] = item.model_copy(update={"max_depth_m": min([*outer, *own])})
    return settings.model_copy(update={"zones": zones, "room_max_depth_m": None, "wall_max_depth_m": {}})


def read_design(data_dir: Path, scheme_id: str) -> DesignSettings | None:
    path = data_dir / design_relative(scheme_id)
    if not path.is_file():
        return None
    try:
        settings = DesignSettings.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(design_format_words(exc)) from exc
    # 檔名與內文代號錯配（搬檔、手改）：不拿別份方案的做法用，也不讓之後照內文代號寫回去蓋掉那一份（Astra 補審 #1087，第十二批第 17 條）。
    if settings.scheme_id != scheme_id:
        raise ValueError(f"設計設定檔 {design_relative(scheme_id).as_posix()} 裡寫的是方案「{settings.scheme_id}」的設計，不是「{scheme_id}」的；"
                         "這份檔被搬過或手改過，網頁不會蓋掉它，請助理把它改正或移走")
    return settings


AUTO_ORIGINAL_DIR = "gradient-originals"  # 原方案是程式定的時候的那一份；內容與讀法在 gradient_jobs.AutoOriginal
_PICK_AGAIN = "先在「原本的房間」選好是哪一份，再重新開跑"


class OriginalRecordRefused(ValueError):
    """記原方案是誰指的那一份讀不出來、或跟設計設定對不上；訊息是給畫面的白話。"""


def chosen_relative(scheme_id: str) -> Path:
    """「原方案是人指的」那一份記號（#2260），跟設計設定檔分開存：設計設定檔格式不動。"""
    return Path("designs") / "chosen-original" / f"{scheme_id}.json"


def auto_original_relative(scheme_id: str) -> Path:
    """「原方案是程式定的」那一份，連那一刻的房間（#2260）。"""
    return Path(AUTO_ORIGINAL_DIR) / f"{scheme_id}.json"


def record_relatives(scheme_id: str) -> list[Path]:
    """原方案是誰指的兩份紀錄：人指的記號、程式定的那一份。跟方案一起封存、還原，同名的新方案才不會接到舊的。"""
    return [chosen_relative(scheme_id), auto_original_relative(scheme_id)]


def own_records(data_dir: Path, scheme_id: str) -> None:
    """讀寫那兩份紀錄之前：沿路沒有連結、解析後還在網頁資料夾裡；不是就丟 ``own_files.LinkedFile``，一個檔都不動。"""
    from aosr.gui.own_files import own_files  # 那一支匯入這一支，只能用到時才載入

    own_files(data_dir, [data_dir / path for path in record_relatives(scheme_id)])


def chosen_original(data_dir: Path, scheme_id: str, original: str) -> bool:
    """``scheme_id`` 指 ``original`` 是不是人指的（有記號）。放進 04 存成的方案，原方案是程式替它指的，人再指一次（就算名字一樣）
    才有記號。記號在、但讀不出來或寫的是別份：丟 :class:`OriginalRecordRefused`，不猜是誰指的。"""
    try:
        kept: object = json.loads((data_dir / chosen_relative(scheme_id)).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except OSError as error:
        raise OriginalRecordRefused(f"「{scheme_id}」的原本的房間是不是人選的，記的那一份打不開；請助理檢查檔案權限") from error
    except ValueError as error:
        raise OriginalRecordRefused(f"「{scheme_id}」的原本的房間是不是人選的，記的那一份讀不出來；{_PICK_AGAIN}") from error
    if kept != {"original_scheme_id": original}:
        raise OriginalRecordRefused(f"「{scheme_id}」的原本的房間是不是人選的，記的那一份跟設計設定對不上；{_PICK_AGAIN}")
    return True


def _names_original(data_dir: Path, settings: DesignSettings) -> bool:
    """這一次存檔把原方案換成另一份了嗎（跟檔裡現在那一份比；還沒有設計設定檔的不算換，讀不懂的算換）。"""
    try:
        stored = read_design(data_dir, settings.scheme_id)
    except (OSError, ValueError):
        return True
    return stored is not None and stored.original_scheme_id != settings.original_scheme_id


def _origin_file(data_dir: Path, settings: DesignSettings, scheme: Scheme, chosen: bool, record: str | None) -> tuple[Path, str] | None:
    """這一次存檔要跟著寫的「原方案是誰指的」那一份；不用寫回 None。

    - ``record``：放進 04 時程式定的，照給的寫。
    - ``chosen``（這一次就是來指原方案的）、或這一次換了原方案：人指的記號。
    - 第一次存就指著原方案的新方案：可能是複製出來的，照內容找得到來源就把來源那一份帶過來（``gradient_jobs.copied_original``）。"""
    name, link = settings.scheme_id, settings.original_scheme_id
    if link is None:
        return None
    if record is None and (chosen or _names_original(data_dir, settings)):
        return data_dir / chosen_relative(name), json.dumps({"original_scheme_id": link})
    if record is None and not (data_dir / design_relative(name)).exists():
        from aosr.gui.gradient_jobs import copied_original  # 那一支匯入這一支，只能用到時才載入

        record = copied_original(data_dir, scheme, link)
    return None if record is None else (data_dir / auto_original_relative(name), record)


def design_files(data_dir: Path, settings: DesignSettings, scheme: Scheme, *, stamp: bool = True, chosen: bool = False,
                 record: str | None = None) -> list[tuple[Path, str]]:
    """要寫的檔與內容，照寫的先後：設計設定，再來（``stamp``）照這一刻的方案記的分區位置（:func:`places_relative`），
    最後是原方案是誰指的那一份（:func:`_origin_file`）。對不上方案、或那一份的位置是連結就丟 ValueError、一份都不給。
    跟方案一起存（``scheme_store``）與單獨存（:func:`write_design`）共用這一份。"""
    problems = mismatches(settings, scheme)
    if problems:
        raise ValueError("；".join(problems))
    files = [(data_dir / design_relative(settings.scheme_id), settings.model_dump_json())]
    if stamp:
        files.append((data_dir / places_relative(settings.scheme_id), json.dumps(zone_places(scheme), ensure_ascii=False, sort_keys=True)))
    if (origin := _origin_file(data_dir, settings, scheme, chosen, record)) is not None:
        own_records(data_dir, settings.scheme_id)
        files.append(origin)
    return files


def write_design(data_dir: Path, settings: DesignSettings, scheme: Scheme, *, stamp: bool = True,
                 after_journal: Callable[[], str | None] | None = None, chosen: bool = False, record: str | None = None,
                 beside: Sequence[Path] = ()) -> str | None:
    """先核對方案再整份換上；對不上就丟 ValueError、不寫。

    設計設定寫好之後才照這一刻的方案寫分區位置（:func:`places_relative`）。``stamp=False`` 位置那一份原樣不動（沒有就照樣沒有）：
    只改設計設定別的欄、沒重看每一區做法的呼叫端用，免得把舊做法蓋章成新切法的。``chosen``：指名存這一份的原方案
    （PUT /api/designs、「原本的房間」那一格），名字跟原本一樣也記成人指的（#2260）。``record``：放進 04 時程式定的那一份。
    ``beside``：``after_journal`` 會新建的檔（放進 04 的方案檔、另存的房間），跟這幾份是同一件事，做法沒存成就一起拿掉。
    幾份是同一件事（第五步 5b 5-10、第二步 g1 2-14）：換第一份之前先記「換到一半」紀錄並持鎖（:func:`hold_swaps`）；位置那一步失敗，
    已換上的做法放回原本的、丟一句白話（修前留著新做法配舊位置，讀的人把新做法當成移過的區拿掉）；行程在中間停掉的，重開網頁時放回。"""
    files = design_files(data_dir, settings, scheme, stamp=stamp, chosen=chosen, record=record)
    try:
        for target, _text in files:
            target.parent.mkdir(parents=True, exist_ok=True)
        held = hold_swaps(data_dir, settings.scheme_id, [*beside, *(target for target, _text in files)])
    except OSError as exc:
        # 紀錄自己寫不進去（例如磁碟滿了）：還沒換上任何一份，照換檔失敗那一句講白話，原始錯誤只進日誌。
        _LOG.warning("每一區的做法換檔前寫「換到一半」紀錄失敗：%s", exc)
        raise OSError(f"每一區的做法沒存成（{plain_reason(exc)}），做法與分區位置都還是原本的") from exc
    with held:
        # 寫完紀錄之後、換第一份之前才改名留著壞掉的位置檔（第四輪第 4 條）：紀錄已經記到它原本的位元組，後面失敗才放得回去。
        try:
            notice = after_journal() if after_journal is not None else None
        except BaseException:
            held.finish()  # 還沒換上任何一份：先刪紀錄再放鎖
            raise
        done: list[Path] = []
        try:
            for target, text in files:
                _replace(target, text)
                done.append(target)
        except OSError as exc:
            # 照紀錄把每一份都放回去（不只已換上的那幾份）：壞位置檔是在寫完紀錄之後才改名移走的，那一份也要照紀錄放回原位（第四輪第 4 條）。
            stuck = put_back(data_dir, held.before, held.before)
            # 全部放回去了才拿掉紀錄（先刪紀錄再放鎖）；有放不回原本的就把紀錄留著、離開 with 時放掉鎖：
            # 清出空間之後重開網頁，:func:`restore_unfinished_swaps` 還能照它把每一份放回去（審查 #1468 第 1 條）。
            if not stuck:
                held.finish()
            _LOG.warning("每一區的做法換檔失敗：%s；放不回原本的：%s", exc, "、".join(stuck) or "沒有")
            if stuck:
                raise OSError(f"每一區的做法存到一半失敗，{'、'.join(stuck)} 放不回原本的：做法與分區位置可能對不上，請助理檢查") from exc
            raise OSError(f"每一區的做法沒存成（{plain_reason(exc)}），做法與分區位置都還是原本的") from exc
        held.finish()
    return notice


def file_words(exc: OSError) -> str:
    """讀寫檔失敗給畫面的一句話：自己丟的白話照講；系統丟的是英文、帶伺服器上的路徑，換成原因。"""
    return str(exc) if exc.errno is None else f"網頁資料夾裡有檔案讀寫不了（{plain_reason(exc)}），請助理檢查權限與磁碟空間"


def plain_reason(exc: OSError) -> str:
    """存檔失敗講給人聽的原因（磁碟滿了、沒有寫入權限，其餘「寫檔失敗」）。"""
    return _PLAIN_REASONS.get(exc.errno, "寫檔失敗") if exc.errno is not None else "寫檔失敗"


# 一起換上的幾份檔「換到一半」紀錄放這裡，一份方案一份：不跟 schemes、designs 最上層的 *.json 放一起（那裡的會被當成方案或做法）。
SAVING_DIR = Path("designs") / "saving"


class UnfinishedSwapRefused(ValueError):
    """這一份方案還留著「換到一半」紀錄（還沒放回原本的）：不准再寫，紀錄檔不准被蓋掉。

    訊息是給人看的白話（沿用 :data:`UNFINISHED_WORDS`）。呼叫端（``gradient_jobs``、``gradient_follow``）都把 ValueError
    轉成 400 加這一句，不會變成 500 或英文。"""


class SwapHold:
    """一次多檔換上持有的「換到一半」紀錄與檔案鎖描述子（#1744）。

    描述子從暫存檔改名成正式紀錄之前就拿著排他 ``flock``，全程同一個描述子不關掉再開，直到 :meth:`finish` 先刪紀錄再關掉
    描述子放鎖。放不回原本的或中途停掉時不叫 :meth:`finish`，離開 ``with`` 只關描述子放鎖、紀錄留著給下次開站放回。"""

    def __init__(self, journal: Path, before: dict[Path, bytes | None], descriptor: int) -> None:
        self.journal = journal
        self.before = before
        self._descriptor = descriptor

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def finish(self) -> None:
        """先刪紀錄、再關描述子放鎖：全部換完或全部放回原本的時候呼叫。"""
        try:
            self.journal.unlink(missing_ok=True)
        finally:
            self.release()

    def release(self) -> None:
        """只關描述子放鎖（可重複呼叫）：留著紀錄或離開 ``with`` 時放掉鎖。"""
        if self._descriptor >= 0:
            descriptor, self._descriptor = self._descriptor, -1
            os.close(descriptor)


def _write_locked_journal(journal: Path, raw: bytes) -> int:
    """先寫成暫存檔、改名成正式紀錄之前先對暫存檔描述子拿排他 ``flock``、再改名；回傳同一個持鎖中的描述子。"""
    temporary = journal.with_name(f".{journal.stem}.{uuid.uuid4().hex}.tmp")
    locked = -1
    try:
        # 透過 _put_bytes 寫暫存檔，寫完整份並維持既有考卷從 _put_bytes 注入磁碟滿的路徑。
        _put_bytes(temporary, raw)
        locked = os.open(temporary, os.O_RDONLY)
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temporary.replace(journal)
    except BaseException:
        if locked >= 0:
            with suppress(OSError):
                os.close(locked)
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise
    return locked


def hold_swaps(data_dir: Path, scheme_id: str, targets: list[Path]) -> SwapHold:
    """幾份檔要當同一件事換上（方案＋做法＋分區位置，或做法＋分區位置）：換第一份之前先把每一份原本的位元組（原本沒有記 null）
    寫成暫存紀錄、改名前先拿排他 ``flock`` 再改名成正式紀錄，回傳持鎖中的 :class:`SwapHold`（正式兩條寫入路共用這一支）。

    這一支是咽喉點：這一份方案的紀錄已經在就拒絕，不覆蓋也不刪。換完呼叫端叫 :meth:`SwapHold.finish` 先刪紀錄再放鎖；
    行程在中間停掉時核心自動放鎖、紀錄留著，重開網頁時 :func:`restore_unfinished_swaps` 照它放回去。"""
    words = unfinished_words(data_dir, scheme_id)
    if words is not None:
        raise UnfinishedSwapRefused(words)
    before = {target: target.read_bytes() if target.exists() else None for target in targets}
    journal = data_dir / SAVING_DIR / f"{scheme_id}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    record = {target.relative_to(data_dir).as_posix(): None if raw is None else base64.b64encode(raw).decode("ascii")
              for target, raw in before.items()}
    descriptor = _write_locked_journal(journal, json.dumps(record).encode("utf-8"))
    return SwapHold(journal, before, descriptor)


def begin_swaps(data_dir: Path, scheme_id: str, targets: list[Path]) -> tuple[Path, dict[Path, bytes | None]]:
    """寫好「換到一半」紀錄後立刻關掉描述子放鎖，回傳紀錄路徑與原本的位元組（回傳時不帶著鎖，等於模擬「寫的人已經死了」）。

    正式的兩條寫入路（:func:`write_design`、``scheme_store._write_staged``）改走 :func:`hold_swaps` 全程持鎖；
    這一支保留原簽名與回傳，供既有考卷直接造出「寫的人已停掉」的未完成紀錄。"""
    with hold_swaps(data_dir, scheme_id, targets) as held:
        return held.journal, held.before


def put_back(data_dir: Path, targets: Iterable[Path], before: Mapping[Path, bytes | None]) -> list[str]:
    """這幾份照原本的位元組放回去（原本沒有的拿掉）；回放不回去的那幾份（資料夾底下的相對路徑）。"""
    stuck: list[str] = []
    for target in targets:
        try:
            old = before[target]
            if old is None:
                target.unlink(missing_ok=True)
            else:
                _put_bytes(target, old)
        except OSError:
            stuck.append(target.relative_to(data_dir).as_posix())
    return stuck


def restore_unfinished_swaps(data_dir: Path) -> None:
    """重開網頁時（建路由那一刻、還沒收任何請求，見 :func:`design_routes`）：上一次一起換上幾份檔換到一半行程就停了，
    照紀錄把每一份放回原本的位元組，都放回去了才拿掉紀錄。讀不懂或放不回去的紀錄留著、寫進日誌（下次重開再試）。

    開站處理紀錄時任何錯都只記日誌、紀錄留著、繼續下一份：網頁不准因為紀錄檔起不來（一個一個補例外種類補不完，
    例如紀錄指到的檔是循環的符號連結時 resolve 會丟 RuntimeError）。寬接只限開站這一支；請求時的那幾支
    （:func:`unfinished_words` 等）照舊用具體的例外。"""
    folder = data_dir / SAVING_DIR
    try:
        journals = sorted(folder.glob("*.json")) if folder.is_dir() else []
    except Exception as exc:
        # 查資料夾本身出任何錯（進不去、I/O 錯）：沒有放回任何一份，寫日誌、網頁照常起來。
        _LOG.warning("還原紀錄的資料夾 %s 讀不到，沒有放回任何一份：%s", SAVING_DIR.as_posix(), exc)
        return
    for journal in journals:
        try:
            _restore_one(data_dir, journal)
        except Exception:
            # 這一份處理時出了沒預期到的錯：寫日誌、紀錄留著、那份方案照舊鎖住，繼續下一份（開站不准因紀錄檔起不來）。
            _LOG.exception("方案 %s 上一次存到一半的紀錄處理時出錯，沒有放回、紀錄留著：這一份先鎖住", journal.stem)


JournalLockState = Literal["locked", "busy", "gone", "replaced"]


@contextmanager
def _try_lock_journal(journal: Path) -> Iterator[JournalLockState]:
    """開站還原（:func:`_restore_one`）對一份「換到一半」紀錄試拿非阻塞排他 ``flock`` 並比 inode（#1744）。

    只給開站還原用；查詢（:func:`unfinished_words`）改讀 ``/proc/locks``、不拿鎖，免得查詢暫時拿鎖害開站跳過還原：
    - ``"locked"``：拿到鎖且路徑上仍是同一個檔；呼叫端離開 ``with`` 時關閉描述子放鎖。
    - ``"busy"``：拿不到鎖（另一個網頁行程還活著正在存）。
    - ``"gone"``：開檔或比對時檔已不存在（剛被正常存檔刪掉）。
    - ``"replaced"``：拿到鎖但路徑上已換成不同 inode（舊檔已被刪或換掉）。"""
    try:
        descriptor = os.open(journal, os.O_RDONLY)
    except FileNotFoundError:
        yield "gone"
        return
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield "busy"
            return
        opened = os.fstat(descriptor)
        try:
            on_path = journal.stat()
        except FileNotFoundError:
            yield "gone"
            return
        if (opened.st_dev, opened.st_ino) != (on_path.st_dev, on_path.st_ino):
            yield "replaced"
            return
        yield "locked"
    finally:
        os.close(descriptor)


def _restore_one(data_dir: Path, journal: Path) -> None:
    """開站時處理一份「換到一半」紀錄：先非阻塞拿鎖並比 inode，拿不到就留著寫日誌；拿到且確認同檔才放回、刪紀錄，全程持鎖。"""
    try:
        with _try_lock_journal(journal) as state:
            if state == "busy":
                _LOG.warning("方案 %s 另一個網頁行程正在存，開站不碰這份紀錄、留著給寫的人收尾", journal.stem)
                return
            if state != "locked":
                return  # 紀錄剛被正常存檔刪掉或換掉：跳過
            try:
                before = _read_journal(data_dir, journal)
            except FileNotFoundError:
                return  # 紀錄剛被正常存檔刪掉：當成沒有這一份
            # 讀不到（OSError：權限不對、紀錄檔變成資料夾）也照讀不懂那一套：寫日誌、跳過、紀錄留著，網頁照常起來。
            # 修前只接讀不懂那幾種，這種錯一路丟出去，整個網頁起不來。
            except (ValueError, TypeError, AttributeError, OSError) as exc:
                _LOG.warning("存到一半的紀錄 %s 讀不懂，沒有放回：%s", journal.name, exc)
                return
            stuck = put_back(data_dir, before, before)
            if stuck:
                _LOG.warning("方案 %s 上一次存到一半，這幾份放不回原本的：%s", journal.stem, "、".join(stuck))
                return
            try:
                journal.unlink(missing_ok=True)
            except OSError as exc:
                # 檔案已經放回原本的，只是紀錄刪不掉（例如 designs/saving 沒有寫入權限）：紀錄留著、這一份先鎖住，
                # 繼續下一份，網頁照常起來。
                _LOG.warning("方案 %s 上一次存到一半的檔案已經放回原本的，但紀錄 %s 刪不掉（%s），留著：這一份先鎖住",
                             journal.stem, journal.name, exc)
                return
            _LOG.warning("方案 %s 上一次存到一半行程就停了，已照紀錄放回原本的", journal.stem)
    except OSError as exc:
        # 開檔／查狀態就讀不到（例如權限不對、循環符號連結）：同樣照讀不懂處理，紀錄留著、網頁照常起來。
        _LOG.warning("存到一半的紀錄 %s 讀不懂，沒有放回：%s", journal.name, exc)


# 還留著「換到一半」紀錄的方案：重開時放不回原本的（磁碟滿、沒有寫入權限），或同一個行程裡放不回來的。這一份先不讀也不寫——
# 讀到的可能是新方案配舊做法（兩次讀到的方案版本一樣，版本核對也抓不到），再存一次還會蓋掉還沒處理的紀錄（審查 #1468 第 2 條）。
UNFINISHED_WORDS = "上一次存到一半，還沒放回原本的；這一份先不讀也不寫，請助理清出磁碟空間或修好寫入權限後重開網頁"
# 還留著「換到一半」紀錄、而且檔案鎖拿不到（寫的人還活著正在存）：請稍後再試，不誤導人去清磁碟重開（#1744）。
SAVING_WORDS = "另一個網頁行程正在存這一份，稍後再試"


def unfinished_swaps(data_dir: Path) -> set[str]:
    """還留著「換到一半」紀錄的方案代號（紀錄檔名就是方案代號）；都放回去了紀錄就拿掉，回空集合。"""
    folder = data_dir / SAVING_DIR
    return {journal.stem for journal in folder.glob("*.json")} if folder.is_dir() else set()


def _read_journal(data_dir: Path, journal: Path) -> dict[Path, bytes | None]:
    """一份「換到一半」紀錄讀成 {目標檔: 原本的位元組}；讀不懂（壞 JSON、欄位不對、路徑跑出資料夾）就丟錯。

    讀不讀得懂只有這一支判：:func:`restore_unfinished_swaps` 跟 :func:`unfinished_words` 共用，不另寫一套。"""
    loaded = json.loads(journal.read_text(encoding="utf-8"))
    return {_inside(data_dir, str(key)): None if raw is None else base64.b64decode(str(raw), validate=True)
            for key, raw in loaded.items()}


def _journal_is_held(journal: Path) -> bool:
    """這份「換到一半」紀錄此刻有沒有行程拿著 FLOCK（只讀 /proc/locks，不拿鎖；#1744）。

    紀錄已消失或 stat 失敗時把 OSError 往外丟給呼叫端判；只有讀不到或解不開 /proc/locks 時寫日誌並回 False，
    讓呼叫端走保守路徑（照紀錄內容回 UNFINISHED_WORDS 或「紀錄讀不懂」，不放行）。"""
    stat = journal.stat()
    try:
        return has_flock(stat, read_proc_locks())
    except (OSError, ValueError, UnicodeError) as exc:
        _LOG.warning("讀不到或解不開 /proc/locks，判不出方案 %s 的寫入行程還活著沒，改走保守阻擋：%s", journal.stem, exc)
        return False


def unfinished_words(data_dir: Path, scheme_id: str) -> str | None:
    """這一份方案還留著「換到一半」紀錄時，回要給人看的那一句白話；沒有紀錄回 None。

    只讀核心公布的 /proc/locks 比對紀錄檔 inode 有沒有 FLOCK、不呼叫 flock（避免查詢暫時拿鎖害開站還原誤判成
    有人在寫而跳過；#1744）。有 FLOCK（寫的人還活著）回 :data:`SAVING_WORDS`；沒有 FLOCK 或讀不到 /proc/locks
    時走保守路徑讀紀錄：讀不懂（壞 JSON、欄位不對、讀不到）回點名紀錄檔那一句，讀得懂回 :data:`UNFINISHED_WORDS`。"""
    try:
        if scheme_id not in unfinished_swaps(data_dir):
            return None
    except OSError as exc:
        # 讀不到紀錄資料夾時不准當成沒有紀錄放行：所有方案都先鎖住，回一句白話點名那個資料夾（審查第 5 輪第 2 條）。
        _LOG.warning("還原紀錄的資料夾 %s 讀不到：%s；無法確認方案 %s 是不是存到一半，先鎖住", SAVING_DIR.as_posix(), exc, scheme_id)
        return (f"還原紀錄的資料夾 {SAVING_DIR.as_posix()} 讀不到，無法確認方案「{scheme_id}」是不是存到一半；"
                "這一份先不讀也不寫，請助理檢查那個資料夾")
    journal = data_dir / SAVING_DIR / f"{scheme_id}.json"
    try:
        held = _journal_is_held(journal)
    except FileNotFoundError:
        return None  # 查到有紀錄、檢查時剛好被正常存檔刪掉：當成沒有紀錄
    except OSError:
        return (f"方案「{scheme_id}」上一次存到一半的紀錄讀不懂；這一份先不讀也不寫，"
                f"請助理檢查 {SAVING_DIR.as_posix()}/{scheme_id}.json")
    if held:
        return f"方案「{scheme_id}」{SAVING_WORDS}"
    try:
        _read_journal(data_dir, journal)
    except FileNotFoundError:
        return None  # 查到有紀錄、要讀時剛好被正常存檔刪掉：當成沒有紀錄（審查第 5 輪第 3 條）
    except (ValueError, TypeError, AttributeError, OSError):  # 讀不到也回「讀不懂」那一句、點名紀錄檔
        return (f"方案「{scheme_id}」上一次存到一半的紀錄讀不懂；這一份先不讀也不寫，"
                f"請助理檢查 {SAVING_DIR.as_posix()}/{scheme_id}.json")
    return f"方案「{scheme_id}」{UNFINISHED_WORDS}"


def unfinished_refusal(data_dir: Path, scheme_id: str) -> JSONResponse | None:
    """這一份方案還留著「換到一半」紀錄（或紀錄讀不懂）時回 409 加那一句白話；沒有紀錄回 None。"""
    words = unfinished_words(data_dir, scheme_id)
    return None if words is None else _error(words, 409)


def _inside(data_dir: Path, relative: str) -> Path:
    target = data_dir / relative
    if not target.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError(f"紀錄裡的 {relative} 不在資料夾底下")
    return target


def _put_bytes(path: Path, raw: bytes) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _replace(path: Path, text: str) -> None:
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _error(message: str, code: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=code)


def design_saved(data_dir: Path, name: str, settings: DesignSettings, scheme: Scheme) -> dict[str, object]:
    """存好之後回給網頁的那幾格（單獨存回整份，跟著方案一起存時放在 ``zone_design`` 那一格）：版本是剛寫好那一份的。"""
    return {"scheme_id": name, "message": "設計設定已儲存", "modes": effective_modes(settings, scheme),
            "version": file_version(data_dir / design_relative(name))}


def _same_design(stored: DesignSettings | None, sent: DesignSettings, scheme: Scheme) -> bool:
    """送來的做法跟檔裡那一份一樣嗎：照原樣比，也照網頁讀到的樣子（深度上限折進每一區之後）比；沒有檔就跟空的一份比。

    「原本的房間」（``original_scheme_id``）不算：算過之後照樣准換——04 分區比較要指一份原方案，搜尋頁那一格
    （``set_baseline``）本來就直接寫檔，凍結的是每一區怎麼做。``picked_corners`` 用 ``resolved_picks`` 比，
    所以「沒這一格」跟「等於舊清單」算一樣、不回 409。"""
    from aosr.gui.plan_corners import resolved_picks

    if resolved_picks(scheme, stored) != resolved_picks(scheme, sent):
        return False
    saved = stored if stored is not None else DesignSettings(scheme_id=sent.scheme_id)
    saved = saved.model_copy(update={"original_scheme_id": sent.original_scheme_id, "picked_corners": None})
    compared = sent.model_copy(update={"picked_corners": None})
    return compared == saved or compared == fold_depths(saved, scheme)


def _frozen_change(data_dir: Path, name: str, sent: DesignSettings, scheme: Scheme) -> bool:
    """算過的方案送來的做法改了東西嗎。檔裡那一份讀不出來（壞掉、錯配）就准寫好的蓋上：讀不出來的沒有誰能拿去用
    （分區比較照「讀不出來」擋），擋下只會讓人卡在壞檔上。"""
    try:
        stored = read_design(data_dir, name)
    except (ValueError, OSError):
        return False
    return not _same_design(stored, sent, scheme)


def _stored_as_sent(path: Path, sent: DesignSettings) -> bool:
    """檔裡的位元組等於這次要寫進去的（寫的時候就是 ``model_dump_json``）嗎；讀不到算不等。"""
    try:
        return path.read_bytes() == sent.model_dump_json().encode("utf-8")
    except OSError:
        return False


def design_refusal(data_dir: Path, name: str, settings: DesignSettings, wanted: str | None, scheme: Scheme,
                   busy: Callable[[], str | None]) -> JSONResponse | None:
    """存做法之前的每一道核對，照先後：代號跟網址、原方案指到自己、版本（``wanted``＝打開時那一版，None 不核）、凍結、
    對不上方案的牆或區。被拒回那一份回應（字句與碼單獨存、跟著方案一起存兩條路一樣），都過了回 None。
    ``busy`` 是 app.py 的 _scheme_in_use：跟方案一起存時方案那一邊已經問過，傳同一個答案進來，兩邊不會一邊凍結一邊沒有。"""
    if settings.scheme_id != name:
        return _error("設計設定的方案代號跟網址不同", 400)
    # 原方案只擋指到自己；那一份被封存了照存、代號留著（還原就接得上，01 寫「不在方案清單裡」）：
    # 做法存不進去會連方案的改動一起卡住（老闆 12-01）。用到原方案的地方各自講它不在。
    if settings.original_scheme_id == name:
        return _error("原方案不能是這一份自己", 400)
    # 打開時那一版（If-Match）不是檔案現在的：別的分頁（或最佳化材料頁的「原本的房間」）先存過，整份蓋回去會洗掉那邊的改動（#1109 r1-3）。
    # 檔裡那一份跟這次要寫的逐字一樣就不算：伺服器上次已經照這一份寫好、只是回覆丟了，網頁拿舊版本重送，沒有誰的改動會被蓋掉（審查 A-4 L2）。
    path = data_dir / design_relative(name)
    if stale(path, wanted) and not _stored_as_sent(path, settings):
        return _error(f"方案「{name}」每一區的做法{STALE_WORDS}", 409)
    frozen = busy()
    if frozen and _frozen_change(data_dir, name, settings, scheme):
        # 方案沒變、只改做法時，方案那一支回「沒有變動」，做法這一支以前照寫，改掉了正在算、或算好要留著比較的那一份
        # （Astra 補審 #1443 第 2 條：別的分頁開算之後，這一頁關掉左右對稱照樣寫進去）。一樣的做法再送一次照收。
        return _error(f"「{name}」{frozen}，每一區的做法不能再改；要留住這一頁改的，按房間名字的選單「複製這一間」存成新的一間", 409)
    problems = mismatches(settings, scheme)
    return _error("；".join(problems), 400) if problems else None


class DesignHandlers:
    """設計設定的讀寫入口；方案只讀不改。

    ``lock`` 跟封存、還原用同一把：先讀完請求，再在鎖裡核方案、寫檔，免得核完方案、還在收請求時
    方案被封存走，留下包外的孤立設計檔（審查第 B 條，考卷 test_write_racing_an_archive_leaves_no_orphan）。
    """

    def __init__(self, data_dir: Path, lock: AbstractContextManager[object],
                 in_use: Callable[[str], str | None] = lambda _name: None) -> None:
        self.data_dir = data_dir
        self.lock = lock
        # 方案正在算或已經有算好的結果（app.py 的 _scheme_in_use）：它的做法跟方案一起凍結。
        self.in_use = in_use

    def _scheme(self, name: str) -> Scheme:
        if not NAME.fullmatch(name):
            raise ValueError("方案代號只收英數字、底線與連字號")
        path = self.data_dir / "schemes" / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有方案「{name}」，設計設定要跟著方案存")
        return checked_scheme(json.loads(path.read_text(encoding="utf-8")))

    async def item(self, request: Request) -> Response:
        name = request.path_params["name"]
        try:
            body: object = await request.json() if request.method == "PUT" else None
            with self.lock:
                scheme = self._scheme(name)
                # 上一次存到一半還沒放回原本的（或紀錄讀不懂）：讀、寫都先擋住（審查 #1468 第 2 條、第四輪第 3 條）。
                refused = unfinished_refusal(self.data_dir, name)
                if refused is not None:
                    return refused
                if request.method == "GET":
                    settings = read_design(self.data_dir, name)
                    # 重新切過、位置對不上的那幾區不交給網頁（也不算進做法）：網頁下一次存檔就拿掉它們，不會連同新位置把舊做法存回去。
                    places, broken = places_or_broken(self.data_dir, name)
                    moved = moved_zones(settings, scheme, places) if settings is not None else []
                    kept = without_zones(settings, moved) if settings is not None else None
                    # 網頁只看得到每一區的深度上限：房間、每面牆兩層先折進去（對不上方案那幾條照舊用原檔列）。
                    shown = fold_depths(kept, scheme) if kept is not None else DesignSettings(scheme_id=name)
                    # scheme_version：讀這一份做法時方案是哪一版（同一把鎖裡，存方案進不來）。網頁打開方案是先讀方案、再另外讀做法，
                    # 中間別的分頁存了就拼成兩版；拿這一格跟先讀到的方案版本比，不同就整組重讀（第五步 5b 5-11，app.js 的 openScheme）。
                    problems = [*mismatches(settings, scheme), *(moved_text(*pair) for pair in moved)] if settings else []
                    display = _display_design_problems(settings, scheme, moved) if settings and problems else []
                    return JSONResponse({
                        "design": shown.model_dump(mode="json"), "version": file_version(self.data_dir / design_relative(name)),
                        "scheme_version": file_version(self.data_dir / "schemes" / f"{name}.json"),
                        "modes": effective_modes(kept, scheme), "mode_words": MODE_WORDS,
                        "problems": problems, **({"display_problems": display} if display else {}),
                        **({"notice": PLACES_BROKEN_WORDS} if broken else {})})
                settings = DesignSettings.model_validate(body)
                # 單獨存做法也要核「打開這一份做法時方案是哪一版」（GET 回的 ``scheme_version``，存回來放 ``Scheme-Version`` 這格標頭；
                # 沒帶不核，跟 If-Match 一樣）：別的分頁把同名的區重切、連同內容不變的做法一起存過，做法位元組與做法版本都沒變，
                # 位置紀錄卻換成新切法的，moved_zones 查不出來；這一頁的做法是對舊切法講的，要擋下（審查 #1468 第 3 條）。
                if stale(self.data_dir / "schemes" / f"{name}.json", request.headers.get("scheme-version")):
                    return _error(f"方案「{name}」{STALE_WORDS}", 409)
                refused = design_refusal(self.data_dir, name, settings, request.headers.get("if-match"), scheme,
                                         lambda: self.in_use(name))
                if refused is not None:
                    return refused
                # 單獨存做法時位置照伺服器現在的方案蓋章：送來的做法寫到的區，位置紀錄跟現在的方案不同，就是別的分頁存方案時
                # 重切過、這一頁的做法是對舊切法講的。照蓋會把「移過」洗掉、舊做法套到新位置（第五步 5b 5-11、第二步 g1 2-03），
                # 照「別處改過」擋下。網頁讀做法時已經拿掉移過的區（見上面 GET），照它拿到的存回來不會被擋。
                places, broken = places_or_broken(self.data_dir, name)  # 壞檔先不動：改名留著挪到寫紀錄之後
                if moved_zones(settings, scheme, places):
                    return _error(f"方案「{name}」的切區{STALE_WORDS}", 409)
                rebuilt = write_design(self.data_dir, settings, scheme, chosen=True,
                                       after_journal=(lambda: set_aside_broken_places(self.data_dir, name)) if broken else None)
                return JSONResponse(design_saved(self.data_dir, name, settings, scheme) | ({"notice": rebuilt} if rebuilt else {}))
        except FileNotFoundError as exc:
            return _error(str(exc), 404)
        except ValidationError as exc:
            return _error(design_format_words(exc, depth=False), 400)
        except (ValueError, OSError) as exc:
            return _error(str(exc), 400)


def design_routes(data_dir: Path, lock: AbstractContextManager[object],
                  in_use: Callable[[str], str | None] = lambda _name: None) -> list[Route]:
    # 網頁開起來那一刻（create_app 建路由、還沒收任何請求）：上一次存到一半行程就停掉的，先照紀錄放回原本的，
    # 第一個讀方案或做法的人才不會讀到新方案配舊做法（第五步 5a M2、5b 5-10）。
    restore_unfinished_swaps(data_dir)
    handlers = DesignHandlers(data_dir, lock, in_use)
    return [Route("/api/designs/{name}", handlers.item, methods=["GET", "PUT"])]
