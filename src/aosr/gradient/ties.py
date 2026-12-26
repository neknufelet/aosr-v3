"""綁定表（#1206，左右對稱的計算那半邊）：成對的兩片 surface 從開跑到結果檔，厚度與空腔逐位相等。

每一片保留自己的 θ 格，另加一張表記「哪兩片成對」；表是空的時，搜尋的每一步都不經過這裡，跟加這張表之前逐位相同。
存法固定：一對裡兩個代號照字串排、對與對也照字串排（``A=B`` 與 ``B=A`` 是同一張表、同一個資料夾名）。
成對的兩片算一個單位，代表是**面序在前**的那一片（設計清單的順序；候選代號、換樣板代號都用它）。

存檔缺這一欄一律是「不綁」：預設值只准是空表，「預設打開」是網頁算新計畫那一層的事，不住在任何存檔模型裡。
這支檔不載入 JAX（只用 numpy），網頁行程也讀得了；梯度取平均那一支住 ``material_gradient.tied_evaluator``。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated

import numpy as np
from numpy.typing import ArrayLike
from pydantic import AfterValidator

from aosr.config.material_gradient import NONE_TARGET, is_fixed_target, target_order
from aosr.gradient.boundary import patch_key
from aosr.gradient.depth_fit import ZoneRange, family_fits, fitting_family, narrowed_family

if TYPE_CHECKING:
    from aosr.config.material_gradient import MaterialGradientSettings
    from aosr.gradient.material_gradient import SurfaceDesign

TiePairs = tuple[tuple[str, str], ...]


class TieRefused(ValueError):
    """開跑前檢查拒收一對綁定。訊息照舊（點名哪一對、哪一項）；``what`` 是哪一項不同（``missing`` 片不在這一場、
    ``fixed`` 固定面，其餘是訊息裡那個中文項目名），給網頁把原因換成白話用（#1206 第 2 支），不改拒收本身。"""

    def __init__(self, message: str, what: str) -> None:
        super().__init__(message)
        self.what = what


def checked_ties(value: Iterable[Sequence[str]]) -> TiePairs:
    """成對的片代號：每一對恰兩片、代號認得、不准自己配自己、同一對不准給兩次、一片只能在一對裡。回固定存法。"""
    seen: dict[str, tuple[str, str]] = {}
    for item in value:
        names = sorted(str(name) for name in item)
        if len(names) != 2:
            raise ValueError(f"綁定要是兩片一對，收到 {list(item)}")
        pair = (names[0], names[1])
        for name in pair:
            try:
                patch_key(name)
            except ValueError as error:
                raise ValueError(f"綁定 {'='.join(str(given) for given in item)}：{error}") from error
        if pair[0] == pair[1]:
            raise ValueError(f"綁定 {pair[0]}={pair[1]}：兩片相同，不能自己配自己")
        for name in pair:
            other = seen.get(name)
            if other == pair:
                raise ValueError(f"綁定 {pair[0]}={pair[1]} 給了兩次")
            if other is not None:
                raise ValueError(f"片 {name} 同時在兩對綁定裡（{other[0]}={other[1]}、{pair[0]}={pair[1]}）：一片只能跟一片成對")
            seen[name] = pair
    return tuple(sorted(set(seen.values())))


Ties = Annotated[TiePairs, AfterValidator(checked_ties)]


def parse_ties(values: Sequence[str]) -> TiePairs:
    """可重複的 ``--tie 片=片``。格式錯、自己配自己、重複、一片在兩對裡都拒收。"""
    pairs = []
    for item in values:
        names = item.split("=")
        if len(names) != 2 or not all(name.strip() for name in names):
            raise ValueError(f"--tie 要寫成 片=片（成對兩片的面片代號，例如 y0@a=yL@a），收到 {item!r}")
        pairs.append((names[0].strip(), names[1].strip()))
    return checked_ties(pairs)


def check_ties_against_start(ties: Iterable[Sequence[str]], designs: Sequence[SurfaceDesign],
                             allowed: Mapping[str, Sequence[str]],
                             ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None, *,
                             settings: MaterialGradientSettings | None = None) -> None:
    """開跑前把綁定表跟起跑配置對一次，點名拒收，不悄悄拿掉綁定。``allowed`` 是展開到每一片的准用清單。

    兩片都要在這一場的面片清單裡、都要是交給搜尋的片（固定面不是）；成對兩片的家族、起跑樣板、θ 上下界、
    深度上限（家族與個案取嚴之後的總深度，以及個案上限本身）、裝法、准用清單要完全相同。
    ``ranges`` 是展開到每一片的可調範圍（#1199，片 → 家族 → 範圍）：每一族的有效產品厚度與空腔範圍都要相同。
    有 ``settings`` 材料設定時，整族或空腔範圍沒寫就沿用材料頁（#1224），產品厚度再照那一片的深度上限切到放得下的規格才比
    （#2162：兩片都限 120 mm 時，填到 100 與填到 150 走得到的一樣；起跑與換進來的每一族同一把，``depth_fit.fitting_family``）。θ 上下界只看得到起跑那一族收窄後的界。
    ``settings`` 給了時比的是兩片換樣板實際走得到的候選（#1213 審查）：沒寫准用清單的片照 ``target_order``，
    兩邊都拿掉個案上限放不下的家族（同 ``template_rounds.alternatives`` 的判法）。一片明列、另一片省略但兩邊實際一樣時算相同
    ——不然存檔替省略的那片補上清單（網頁存檔照上限篩過），綁定就憑空多一條。沒給 ``settings`` 只比原文。
    """
    by_id = {design.surface_id: design for design in designs}

    def effective(name: str) -> tuple[str, ...] | None:
        listed = allowed.get(name)
        if settings is None:
            return None if listed is None else tuple(listed)
        cap = by_id[name].max_depth_m
        chosen = target_order(settings) if listed is None else listed
        reachable = [target for target in chosen if cap is None or target == NONE_TARGET or is_fixed_target(target)
                     or family_fits(settings.family_by_id(target), cap)]
        # 明列的清單在 expanded_allowed_targets 已排成固定順序，順序不帶意思：兩邊都排好再比。
        return tuple(sorted(reachable))

    def effective_ranges(name: str) -> Mapping[str, object] | None:
        listed = (ranges or {}).get(name)
        if settings is None or not ranges:
            return listed
        given = listed or {}
        effective: dict[str, object] = dict(given)
        cap = by_id[name].max_depth_m
        for family in settings.family:
            override = given.get(family.id)
            actual = family if override is None else narrowed_family(family, override)
            actual = fitting_family(actual, actual.max_total_depth_m if cap is None else cap)
            effective[family.id] = (actual.thicknesses_m, actual.cavity_range_m)
        return effective

    for first, second in checked_ties(ties):
        label = f"綁定 {first}={second}"
        for name in (first, second):
            if name not in by_id:
                raise TieRefused(f"{label}：片 {name} 不在這一場的面片清單 {list(by_id)}", "missing")
            if by_id[name].fixed_material_id is not None:
                raise TieRefused(f"{label}：{name} 是固定面，不是交給搜尋的片，不能綁", "fixed")
        left, right = by_id[first], by_id[second]
        compared: tuple[tuple[str, object, object], ...] = (
            ("家族", left.family_id, right.family_id), ("起跑樣板", left.preset_id, right.preset_id),
            ("θ 上下界", (left.lower, left.upper), (right.lower, right.upper)),
            ("深度上限", (left.max_total_depth_m, left.max_depth_m), (right.max_total_depth_m, right.max_depth_m)),
            ("裝法", left.mount, right.mount), ("准用清單", effective(first), effective(second)),
            ("可調範圍", effective_ranges(first), effective_ranges(second)))
        for words, mine, theirs in compared:
            if mine != theirs:
                raise TieRefused(f"{label}：{words}不同（{first} 是 {mine!r}，{second} 是 {theirs!r}）；"
                                 "成對兩片要完全相同，不會自動拿掉綁定", words)


def check_ties_in_surfaces(ties: Iterable[Sequence[str]], names: Sequence[str], what: str) -> None:
    """帳本標頭用：綁定表的每一片都要在那本帳的面裡。"""
    missing = sorted({name for pair in ties for name in pair if name not in names})
    if missing:
        raise ValueError(f"綁定表的片 {missing} 不在{what}的面裡")


def tie_followers(ties: Iterable[Sequence[str]], names: Sequence[str]) -> dict[str, str]:
    """成對裡面序在後的那一片 → 面序在前的那一片（``names`` 是面序）；表是空的回空表。"""
    order = {name: index for index, name in enumerate(names)}
    pairs = tuple(ties)
    check_ties_in_surfaces(pairs, names, "這一場")
    found: dict[str, str] = {}
    for pair in pairs:
        leader, follower = sorted(pair, key=lambda name: order[name])
        found[follower] = leader
    return found


# ---- θ 那一側：哪幾格成對、平均梯度、不變量 ----

Cells = tuple[tuple[int, int], ...]


class TieBroken(RuntimeError):
    """成對的兩格 θ 不是逐位相等：搜尋不變量壞了。刻意不是 ``ValueError``——不准被當成「輸入不合」吞掉或改道。"""


def tied_cells(designs: Sequence[SurfaceDesign], ties: Iterable[Sequence[str]]) -> Cells:
    """成對兩片的 θ 格號（面序在前的那一片在前）：厚度配厚度、空腔配空腔。沒有 θ 格的片（不貼）不出格。"""
    first_cell: dict[str, tuple[int, int]] = {}
    offset = 0
    for design in designs:
        first_cell[design.surface_id] = (offset, len(design.variables))
        offset += len(design.variables)
    cells: list[tuple[int, int]] = []
    for follower, leader in tie_followers(ties, list(first_cell)).items():
        (mine, count), (theirs, other) = first_cell[leader], first_cell[follower]
        if count != other:
            raise TieBroken(f"成對的 {leader} 與 {follower} 的 θ 格數不同（{count} 對 {other}）：兩片不是同一個樣板")
        cells.extend((mine + index, theirs + index) for index in range(count))
    return tuple(sorted(cells))


def check_tied_equal(theta: ArrayLike, cells: Cells, where: str, names: Sequence[str] = ()) -> None:
    """不變量的唯一咽喉點：成對的格要逐位相等（比位元組，不是比數值），不等就拋 :class:`TieBroken`。"""
    if not cells:
        return
    values = np.asarray(theta)
    for first, second in cells:
        if values[first].tobytes() != values[second].tobytes():
            label = f"{names[first]} 與 {names[second]}" if len(names) else f"θ 第 {first} 格與第 {second} 格"
            raise TieBroken(f"{where}：成對的 {label}不相等（{float(values[first]).hex()} 對 "
                            f"{float(values[second]).hex()}）；成對兩片每一步都要逐位相等，這一場不能再往下跑")


def check_ties_hold(theta: ArrayLike, designs: Sequence[SurfaceDesign], ties: Iterable[Sequence[str]],
                    where: str) -> None:
    """帶片代號的不變量檢查（取規格、候選跳點、換樣板、每一輪進來時用）；表是空的什麼都不做。"""
    pairs = tuple(ties)
    if pairs:
        names = [f"{design.surface_id}.{name}" for design in designs for name in design.variables]
        check_tied_equal(theta, tied_cells(designs, pairs), where, names)


def unit_offsets(designs: Sequence[SurfaceDesign],
                 ties: Iterable[Sequence[str]]) -> tuple[dict[str, str], dict[str, list[int]]]:
    """成對算一個單位：回（跟著走的片 → 出候選的那一片，每一片 → 它那個單位每一片的 θ 起始格號，自己在最前）。
    表是空的時每一片自己就是一個單位。"""
    offsets: dict[str, int] = {}
    offset = 0
    for design in designs:
        offsets[design.surface_id] = offset
        offset += len(design.variables)
    pairs = tuple(ties)
    followers = tie_followers(pairs, list(offsets)) if pairs else {}
    units = {name: [start] for name, start in offsets.items()}
    for follower, leader in followers.items():
        units[leader].append(offsets[follower])
    return followers, units
