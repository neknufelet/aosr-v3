"""01「採用這一間」帶進 02 的兩份提醒（#1991）：現在這一份方案的早反射提醒單，與它來自哪一間決賽房、那一間附近擺位的低頻摘要。

**交接紀錄是側檔。** 放在資料目錄的 ``stage-one-handoffs/<方案代號>.json``，只記「哪一場、第幾間、採用那一刻的房間與擺位」；
方案檔一個位元組都不動，所以方案版本、搜尋帳本、低頻與物理身分都不會因為有沒有交接而變。附近擺位的數字不抄一份，
要看的時候回原本那場搜尋的資料夾讀、重新核對。

**採用了還不算，存了才算。** 採用當下先記一筆，連同那一刻的牆；之後存方案，房間與擺位跟那一筆相同（差不到 :data:`SAME_M`）才
認定這份方案來自那一間，另存新名字也跟著帶過去。之後再改房、改擺位或改牆面，來源照樣留著，但每一項是否還吻合照實標。
採用後沒存就改掉擺位、又直接另存成新名字的，認不出來源，那一份就沒有來源可講；刪掉以後同名重建的也沒有（:func:`note_saved`）。

**側檔說的不算數，原搜尋重建得出來才算。** 代號只收一段普通名字，要讀寫的位置不准是連結、不准落在資料目錄外；側檔寫的那一席
要從原搜尋重建一次，房間與擺位真的是採用時記的那一間，才把它的附近擺位掛上來。拒讀的原因不帶檔案內容與這台機器的路徑。

兩份都只提醒、不計分、不淘汰；讀不到、算不出來就寫原因，不擋 02 開方案，也不擋採用與存檔。
"""
from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Annotated, Final, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field

from aosr.geometry.shoebox import Room
from aosr.gui.gradient_jobs import write_text_atomic
from aosr.gui.material_editor import user_library_path
from aosr.gui.material_names import registered_entry
from aosr.gui.plan_corners import opening_matcher
from aosr.gui.scheme_view import view_path
from aosr.gui.search_exec import SEARCH_ID
from aosr.gui.zone_design import DesignSettings, ZoneDesign, read_design
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries, load_user_library
from aosr.physics.report_plan import RoomPlan
from aosr.reporting.early_reflection_advisory import NOTICE, early_reflection_advisory
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import own_walls_key
from aosr.search.run import ComputeFailed, IdentityChanged
from aosr.search.stage_one_nearby import OutsideFolder, own_path, plain_reason, without_paths
from aosr.search.stage_one_reflections import OpeningRule, builtin_opening, pick_openings
from aosr.search.store import (
    IDENTITY_FILE, LEDGER_FILE, PROJECT_FILE, PURPOSE_FILE, REFINE_DIR, SETTINGS_FILE, SearchStore, candidate_name,
)

HANDOFF_DIR: Final = "stage-one-handoffs"
KEEP: Final = 10
# 網頁表單來回會把座標四捨五入到小數第 9 位；差不到一微米就是同一個位置。
SAME_M: Final = 1e-6
SOURCE_SAME = "目前的房間、擺位與牆面還是採用時那一間，附近擺位的數字適用"
SOURCE_UNKNOWN = "核對不出這份方案真的來自那一間，不掛它的附近擺位"
_LOG = logging.getLogger(__name__)
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Vec3 = tuple[float, float, float]


class FinalistGeometry(BaseModel):
    """採用那一刻的房間與擺位：外框、平面推切量（沒有平面與全零平面同樣是空的）、喇叭與每一個座位點。"""

    model_config = _FROZEN
    room_m: Vec3
    plan: tuple[str, tuple[float, ...]] | None
    speakers: dict[str, Vec3]
    receivers: dict[str, Vec3]

    @classmethod
    def of(cls, room: Room, plan: RoomPlan | None, speakers: Mapping[str, Vec3], receivers: Mapping[str, Vec3]) -> Self:
        cells: tuple[float, ...] = () if plan is None else (
            *(value for side in (plan.left, plan.right) for value in (side.front_inset_m, side.back_inset_m)),
            *(value for corner in (plan.front_left, plan.front_right, plan.back_left, plan.back_right)
              for value in (corner.along_end_m, corner.along_side_m)))
        return cls(room_m=(room.Lx, room.Ly, room.Lz), plan=(plan.front_wall, cells) if plan is not None and any(cells) else None,
                   speakers=dict(speakers), receivers=dict(receivers))

    @classmethod
    def of_scheme(cls, scheme: Scheme) -> Self:
        return cls.of(scheme.scene.room_m, scheme.scene.plan, {name: point.as_tuple() for name, point in scheme.speakers.items()},
                      {point.receiver_id: point.position_m for point in scheme.receiver_set.points})

    def same_room(self, other: FinalistGeometry) -> bool:
        if (self.plan is None) != (other.plan is None):
            return False
        if self.plan is not None and other.plan is not None and (
                self.plan[0] != other.plan[0] or not _near(self.plan[1], other.plan[1])):
            return False
        return _near(self.room_m, other.room_m)

    def same_placement(self, other: FinalistGeometry) -> bool:
        return all(one.keys() == two.keys() and all(_near(place, two[name]) for name, place in one.items())
                   for one, two in ((self.speakers, other.speakers), (self.receivers, other.receivers)))


def _near(one: Sequence[float], other: Sequence[float]) -> bool:
    return all(abs(a - b) <= SAME_M for a, b in zip(one, other, strict=True))


# 側檔裡的代號都只准是一段普通名字：不收空的、斜線、反斜線、「..」與絕對路徑。
Code = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,199}$")]


class FinalistHandoff(BaseModel):
    """採用一次的紀錄。``walls_key`` 是採用當下那一間的牆（見 :func:`_adopted_walls`）；``pending``：採用了、還沒存成方案。"""

    model_config = _FROZEN
    job_id: Code
    search_id: Code
    trial_number: int = Field(ge=0)
    adopted_at: str
    geometry: FinalistGeometry
    walls_key: str = Field(min_length=1)
    searched_walls_key: str | None = Field(default=None, description="那場搜尋算分用的牆；追回來源時拿來核對是不是同一場")
    pending: bool = False

    def matches(self, now: FinalistGeometry) -> bool:
        return self.geometry.same_room(now) and self.geometry.same_placement(now)

    def same_seat(self, other: FinalistHandoff) -> bool:
        return (self.job_id, self.trial_number) == (other.job_id, other.trial_number)


class HandoffFile(BaseModel):
    """一份方案的採用紀錄，新的在前、最多留 :data:`KEEP` 筆。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.stage_one_handoff.v1"] = "aosr.stage_one_handoff.v1"
    scheme_id: Code
    adoptions: tuple[FinalistHandoff, ...] = ()


def handoff_path(data_dir: Path, scheme_id: str) -> Path:
    """代號規則跟方案旁邊的畫面側檔同一條。"""
    return data_dir / HANDOFF_DIR / view_path(data_dir, scheme_id).name


def _own_handoff_path(data_dir: Path, scheme_id: str) -> Path:
    """讀寫側檔之前都走這一支：側檔資料夾或側檔是連結、解析後落在資料目錄外，就丟 OutsideFolder，不讀也不寫。"""
    return own_path(data_dir, handoff_path(data_dir, scheme_id))


def read_handoffs(data_dir: Path, scheme_id: str) -> HandoffFile:
    """沒有側檔回空的；壞掉、連到別處或裝的是別份方案丟 ValueError，不當成沒有。"""
    path = _own_handoff_path(data_dir, scheme_id)
    if not path.is_file():
        return HandoffFile(scheme_id=scheme_id)
    found = HandoffFile.model_validate_json(path.read_bytes())
    if found.scheme_id != scheme_id:
        raise ValueError(f"交接紀錄裡寫的是方案「{found.scheme_id}」，不是「{scheme_id}」")
    return found


def _write(data_dir: Path, scheme_id: str, adoptions: Sequence[FinalistHandoff]) -> None:
    path = _own_handoff_path(data_dir, scheme_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, HandoffFile(scheme_id=scheme_id, adoptions=tuple(adoptions[:KEEP])).model_dump_json())


def _without_picked_corners(scheme: Scheme) -> Scheme:
    plan = scheme.scene.plan
    return scheme if plan is None else scheme.model_copy(update={"scene": scheme.scene.model_copy(
        update={"plan": plan.model_copy(update={"corner_materials": None})})})


def _adopted_walls(adopted: Scheme, candidate: Scheme, library: Sequence[LibraryEntry], settings: DesignSettings | None) -> str:
    """採用那一間的牆面指紋。

    採用只換房間與擺位，使用者搜完之後才換的牆材會原樣帶進來，那場搜尋沒算過它。所以先照搜尋同一支快照整理出初始牆面
    （03 貼上去的不算）跟候選比：同一套就記採用後方案的指紋；不是同一套就記候選的，存檔後照實標成牆面不同。
    斜牆材質採用時已經逐角核過（``room_search._check_new_corners``），這裡兩邊都不比。"""
    from aosr.gui.room_search import stage_one_snapshot  # 那一支很大，只有採用時才用得到

    base = stage_one_snapshot(adopted.model_copy(update={"speaker_setup": None}), library=library, settings=settings)
    same = own_walls_key(_without_picked_corners(base)) == own_walls_key(_without_picked_corners(candidate))
    return own_walls_key(adopted if same else candidate)


def remember_adoption(data_dir: Path, source: tuple[str, str, int], user: Scheme, candidate: Scheme, adopted: Mapping[str, object], *,
                      library: Sequence[LibraryEntry], settings: DesignSettings | None) -> None:
    """照真的回給網頁的那一份記房間、擺位與牆；``source``＝（工作代號、搜尋代號、第幾間）。記不進去只寫日誌，採用照常。"""
    try:
        document, given = user.model_dump(mode="json"), json.loads(json.dumps(adopted))
        for name in ("room_m", "plan", "surface_zones_by_wall", "impedance_pa_s_per_m_by_wall"):
            document["scene"].pop(name, None)
            if given[name] is not None:  # 兩種牆面寫法只准留一種，空的那一格不能寫成 None
                document["scene"][name] = given[name]
        document["speakers"] |= given["speakers"]
        for point in document["receiver_set"]["points"]:
            point["position_m"] = given["receivers"].get(point["receiver_id"], point["position_m"])
        scheme = Scheme.model_validate(document)
        fresh = FinalistHandoff(job_id=source[0], search_id=source[1], trial_number=source[2], pending=True,
                                geometry=FinalistGeometry.of_scheme(scheme), searched_walls_key=own_walls_key(candidate),
                                walls_key=_adopted_walls(scheme, candidate, library, settings),
                                adopted_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="microseconds"))
        kept = [item for item in read_handoffs(data_dir, user.scheme_id).adoptions if not (item.pending and item.same_seat(fresh))]
        _write(data_dir, user.scheme_id, [fresh, *kept])
    except (OSError, ValueError, KeyError, TypeError) as error:
        _LOG.warning("採用第一階段試算 %s 的交接紀錄沒寫成：%s", source[2], error)


def _elsewhere(data_dir: Path, scheme_id: str) -> list[tuple[str, FinalistHandoff]]:
    """另存新名字時，來源可能在哪幾份：只看方案檔還在的。每一份給還沒存過的採用，加它自己現在的來源那一筆，新的在前；
    已經刪掉的方案留下的側檔一律不算，壞掉或連到別處的跳過。"""
    found: list[tuple[str, FinalistHandoff]] = []
    for path in sorted(own_path(data_dir, data_dir / HANDOFF_DIR).glob("*.json")):
        if path.stem == scheme_id or not (data_dir / "schemes" / path.name).is_file():
            continue
        try:
            adoptions = read_handoffs(data_dir, path.stem).adoptions
        except (OSError, ValueError) as error:
            _LOG.warning("交接紀錄 %s 讀不回，略過：%s", path.name, error)
            continue
        current = next((item for item in adoptions if not item.pending), None)
        found.extend((path.stem, item) for item in adoptions if item.pending or item is current)
    return sorted(found, key=lambda item: item[1].adopted_at, reverse=True)


def _retired(data_dir: Path, scheme_id: str, package_id: str = "*") -> list[Path]:
    """刪掉的方案收起來的側檔：改了副檔名，誰都不會把它當成現在的紀錄。"""
    return sorted(own_path(data_dir, data_dir / HANDOFF_DIR).glob(f"{scheme_id}.archived-{package_id}"))


def retire_handoffs(data_dir: Path, scheme_id: str, package_id: str) -> None:
    """方案刪掉了：側檔跟著收起來（改名、不刪），同名新方案不會接到舊來源。收不起來只寫日誌，刪方案照常。"""
    try:
        path = _own_handoff_path(data_dir, scheme_id)
        if path.is_file():
            path.rename(path.with_name(f"{scheme_id}.archived-{package_id}"))
    except (OSError, ValueError) as error:
        _LOG.warning("刪掉的方案「%s」的第一階段交接紀錄沒收起來：%s", scheme_id, error)


def revive_handoffs(data_dir: Path, package_id: str) -> None:
    """那一包救回來了：側檔改回原名。救回只准發生在原名沒有方案的時候，這時還占著原名的側檔沒有主人，讓開。"""
    try:
        for path in _retired(data_dir, "*", package_id):
            own_path(data_dir, path).replace(_own_handoff_path(data_dir, path.name.split(".", 1)[0]))
    except (OSError, ValueError) as error:
        _LOG.warning("救回方案時第一階段交接紀錄沒跟著回來：%s", error)


def note_saved(data_dir: Path, scheme: Scheme, *, created: bool) -> None:
    """方案存好之後呼叫：房間與擺位跟某一筆採用相同，就把那一筆記到這個名字底下、排最前面。分三種：

    * 存回原本那一份：只認它自己名下的紀錄。
    * 另存新名字（``created``）：認還沒存過的採用（認了就用掉，不能再用第二次），或還在的那幾份方案現在的來源。
    * 刪掉以後同名重建（``created``，這個名字卻已經有側檔、或收起來的側檔）：名下以前的紀錄不論存過沒有都不沿用、當場清掉；
      別份方案只認還沒存過的採用，不認它們現在的來源——只剩幾何可猜，猜錯就是把別人的數字掛上來。

    記不進去只寫日誌，存檔照常。"""
    try:
        if not own_path(data_dir, data_dir / HANDOFF_DIR).is_dir():
            return
        name, now = scheme.scheme_id, FinalistGeometry.of_scheme(scheme)
        before = read_handoffs(data_dir, name).adoptions
        reborn = created and (handoff_path(data_dir, name).is_file() or bool(_retired(data_dir, name)))
        own = () if created else before
        others = [(owner, item) for owner, item in _elsewhere(data_dir, name) if item.pending or not reborn] if created else []
        owner, match = next(((owner, item) for owner, item in [*((name, item) for item in own), *others] if item.matches(now)),
                            (name, None))
        kept = own
        if match is not None:
            # 牆面指紋帶著採用當下那一個，不拿正在存的這一份重算，才標得出牆改過。
            kept = (match.model_copy(update={"pending": False}), *(item for item in own if not item.same_seat(match)))
        if kept != before:
            _write(data_dir, name, kept)
        if match is not None and match.pending and owner != name:
            _write(data_dir, owner, [item for item in read_handoffs(data_dir, owner).adoptions if item != match])
    except (OSError, ValueError) as error:
        _LOG.warning("方案「%s」的第一階段交接紀錄沒跟著存：%s", scheme.scheme_id, error)


class _Materials(NamedTuple):
    """一份材料庫（內建在前、使用者在後）與照它認門窗的那支判斷；兩樣都只讀。"""

    library: tuple[LibraryEntry, ...]
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool]


@cache
def _builtin_materials() -> _Materials:
    """內建材料跟著程式走，行程活著就不會變，只建一次。"""
    library = builtin_entries()
    return _Materials(library, opening_matcher(library))


_last_user_materials: tuple[bytes, _Materials] | None = None  # 上一份讀好的使用者材料庫：（檔案內容、建好的）；整組一次換掉


def _user_library_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _materials(path: Path) -> _Materials:
    """內建加使用者材料庫；02 每存一次就重讀方案，內容沒變就用上一份建好的（#1993：每次重建多等約 30 毫秒）。

    認「檔案在不在」與「內容每一個位元組」，不看修改時間，改寫馬上算數。讀不進來照樣丟出去、什麼都不記；
    讀的前後內容不同（正好被改寫）的那一次也不記，免得把新的記在舊內容名下。"""
    global _last_user_materials
    content, last = _user_library_bytes(path), _last_user_materials
    if content is None:
        return _builtin_materials()
    if last is not None and last[0] == content:
        return last[1]
    library = (*_builtin_materials().library, *load_user_library(path))
    found = _Materials(library, opening_matcher(library))
    if _user_library_bytes(path) == content:
        _last_user_materials = (content, found)
    return found


def _opening_rule(materials: _Materials, settings: DesignSettings | None) -> OpeningRule:
    """02 認得比搜尋那一邊多：使用者自己的材料庫與設計設定都在，跟分區頁認門窗同一條。"""
    library, matches = materials

    def rule(wall: str, zone_id: str, material: SurfaceMaterial) -> bool | None:
        setting = None if settings is None else settings.zones.get(wall, {}).get(zone_id)
        behind = material.wall if isinstance(material, MountedOnWall) else material
        if (setting is not None and setting.opening is not None) or matches(behind, setting):
            return True
        return False if registered_entry(behind, library) is not None else builtin_opening(wall, zone_id, material)

    return rule


def _no_reflections(error: object) -> dict[str, object]:
    return {"state": "failed", "notice": NOTICE, "basis": "現在存著的這一份方案",
            "reason": f"早反射提醒沒算成：{'；'.join(str(error).splitlines())}", "openings": [], "unrecognized_zones": [],
            "summary": None, "ceiling": None, "corners": None}


def live_reflections(data_dir: Path, scheme: Scheme) -> dict[str, object]:
    """現在存著的這一份方案當場算一次（純幾何、毫秒級）；幾何核心不收的給白話原因。"""
    try:
        materials = _materials(user_library_path(data_dir))
    except (OSError, ValueError):
        materials = _builtin_materials()
    try:
        settings = read_design(data_dir, scheme.scheme_id)
    except (OSError, ValueError):
        settings = None
    try:
        openings, unrecognized = pick_openings(scheme, _opening_rule(materials, settings))
        advisory = early_reflection_advisory(scheme, openings=openings)
    except ValueError as error:
        return _no_reflections(error)
    document = advisory.model_dump(mode="json", include={"openings", "summary", "ceiling", "corners"})
    return _no_reflections("") | {"state": "done", "reason": "", "unrecognized_zones": list(unrecognized), **document}


class SourceRefused(ValueError):
    """側檔說的來源核對不過：不是那一席、不是那一場，或位置連到別處。"""


def _source_files(store_dir: Path, trial: int) -> list[Path]:
    """追回來源會讀到的每一個檔：搜尋快照、帳本、細算摘要、那一席的候選方案，與細算資料夾裡那一席的所有檔。

    細算資料夾要先核過才列檔名：它是連結就丟 OutsideFolder，外面連列都不列。"""
    refined, result = own_path(store_dir, store_dir / REFINE_DIR), store_dir / candidate_name(trial)
    return [*(store_dir / name for name in (PROJECT_FILE, SETTINGS_FILE, PURPOSE_FILE, IDENTITY_FILE, LEDGER_FILE, "stage_one_refine.json")),
            result, SearchStore.scheme_path_for(result), refined, *refined.glob(f"*{result.stem}*")]


def _source_folder(data_dir: Path, source: FinalistHandoff) -> Path:
    """原本那場搜尋的資料夾：代號合法、那一個工作跑的就是這一場，而且要讀的每一個檔都真的在資料目錄裡。"""
    from aosr.gui.search_jobs import ID_FILE, JOB_ID  # 那一支匯入這裡，只能用到時才取

    if not SEARCH_ID.fullmatch(source.search_id) or not JOB_ID.fullmatch(source.job_id):
        raise SourceRefused("交接紀錄的搜尋代號或工作代號不合法")
    folder = data_dir / "searches" / source.search_id
    try:
        linked = own_path(data_dir, data_dir / "search-jobs" / source.job_id / ID_FILE)
        own_path(data_dir, folder)
        for path in _source_files(folder, source.trial_number):
            own_path(data_dir, path)
        recorded = linked.read_text(encoding="utf-8").strip()
    except OutsideFolder as error:
        raise SourceRefused(str(error)) from error
    except (OSError, ValueError) as error:
        raise SourceRefused(f"那一個搜尋工作的紀錄讀不到（{plain_reason(error)}），核對不了是不是這一場") from error
    if recorded != source.search_id:
        raise SourceRefused("那一個搜尋工作跑的不是交接紀錄寫的這一場")
    return folder


def _check_seat(store: SearchStore, source: FinalistHandoff) -> None:
    """從原搜尋重建那一席真的方案（跟 01 採用同一支），房間、擺位與牆都要是側檔記的那一間。"""
    from aosr.search.stage_one_trial import adoption_scheme

    seat = adoption_scheme(store, source.trial_number)
    if not source.matches(FinalistGeometry.of_scheme(seat)):
        raise SourceRefused(f"原搜尋的試算 {source.trial_number} 重建出來，房間或擺位不是採用時記的那一間")
    if source.searched_walls_key is not None and source.searched_walls_key != own_walls_key(seat):
        raise SourceRefused(f"原搜尋的試算 {source.trial_number} 重建出來，牆面不是採用時記的那一間")


def _nearby_of(data_dir: Path, source: FinalistHandoff) -> tuple[dict[str, object] | None, str, bool]:
    """回原本那場搜尋的資料夾核對那一席、讀它的附近擺位；（內容、沒有內容的原因、來源能不能說吻合）。

    只有整場搜尋不在了才照側檔說：沒有東西可以反駁它，也沒有數字可掛。其餘核對不過、重建不了的一律不說吻合。"""
    from aosr.search.stage_one_shortlist import seat_nearby

    try:
        folder = _source_folder(data_dir, source)
        if not folder.exists():
            return None, "原本那場搜尋的資料夾讀不到：已經不在了", True
        store = SearchStore.open(folder)
        _check_seat(store, source)
    except SourceRefused as error:
        return None, f"來源核對不過：{error}", False
    except (OSError, ValueError, KeyError, ComputeFailed, IdentityChanged) as error:
        return None, f"來源核對不了，原本那場搜尋讀不回：{plain_reason(error)}", False
    try:
        found = seat_nearby(store, source.trial_number)
    except (OSError, ValueError, KeyError) as error:
        return None, f"那一場的細算摘要讀不回：{plain_reason(error)}", True
    return (None, "那一場細算沒有附近擺位這份附件", True) if found is None else (found.model_dump(mode="json"), "", True)


def _changed_note(room: bool, placement: bool, walls: bool) -> str:
    changed = [name for name, same in (("房間", room), ("擺位", placement), ("牆面材料", walls)) if not same]
    return SOURCE_SAME if not changed else f"採用之後改過{'、'.join(changed)}，附近擺位的數字只供原決賽擺位參考"


def _no_source(reason: str) -> dict[str, object]:
    return {"state": "failed", "notice": NOTICE, "reason": without_paths(reason)}


def finalist_source(data_dir: Path, scheme: Scheme) -> dict[str, object] | None:
    """這份方案來自第一階段哪一間；從來沒採用過回 None。``matches`` 要原搜尋那一席核對得過、而且三樣都沒改。"""
    try:
        saved = [item for item in read_handoffs(data_dir, scheme.scheme_id).adoptions if not item.pending]
    except (OSError, ValueError) as error:
        return _no_source(f"交接紀錄讀不回：{plain_reason(error)}")
    if not saved:
        return None
    source, now = saved[0], FinalistGeometry.of_scheme(scheme)
    room, placement = source.geometry.same_room(now), source.geometry.same_placement(now)
    walls = source.walls_key == own_walls_key(scheme)
    nearby, reason, trusted = _nearby_of(data_dir, source)
    return {"state": "found", "notice": NOTICE, "reason": reason, "job_id": source.job_id, "search_id": source.search_id,
            "trial": source.trial_number, "adopted_at": source.adopted_at, "room_matches": room, "placement_matches": placement,
            "walls_match": walls, "matches": trusted and room and placement and walls,
            "note": _changed_note(room, placement, walls) if trusted else SOURCE_UNKNOWN, "nearby_placements": nearby}


def reminders(data_dir: Path, scheme: Scheme) -> dict[str, object]:
    """02 讀方案時多給的兩格；任何一格出意外（連沒料到的錯）都只影響自己那一格，方案照樣開得起來。"""
    try:
        live = live_reflections(data_dir, scheme)
    except Exception as error:
        _LOG.exception("方案「%s」的早反射提醒出了沒料到的錯", scheme.scheme_id)
        live = _no_reflections(f"{type(error).__name__}：{error}")
    try:
        source = finalist_source(data_dir, scheme)
    except Exception as error:
        _LOG.exception("方案「%s」追回決賽來源時出了沒料到的錯", scheme.scheme_id)
        source = _no_source(f"來源沒追成：{type(error).__name__}：{plain_reason(error)}")
    return {"early_reflections": live, "finalist_source": source}
