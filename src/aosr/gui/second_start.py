"""兩張卡各跑一份時，第 2 份從哪裡開始（#2081）。純函式：不開行程、不寫檔、不亂數，同一份計畫每次回同一個。

第 1 份照使用者設定的起點（``gradient_plan`` 照「從哪種材料開始」挑的每區樣板），一格不動。第 2 份每一區交給搜尋的面：

1. 換成它可用清單裡、排在第 1 份那一種後面的下一種可調材料（設定檔的家族順序，排到最後從頭再數；放不下的跳過）。
   沒寫清單的面＝全部可調材料。換上的是那一種的換樣板構造（``template_preset``），跟換樣板那一步同一個。
2. 只有一種可調材料、清單裡有「不貼」：第 2 份這一面從不貼開始。
3. 都沒得換：照第 1 份。

固定的面（指定材料、保留原牆）不動。成對的兩片（左右對稱）要同一個起點：兩片算出來不同就都照第 1 份。
可用清單勾了指定成品的方案沒有第 2 份：替身裝進格子之前，指定成品是用第 1 份的起點核的，換了起點就要重建替身（另開票）。
沒有任何一面換得了也沒有第 2 份（:func:`second_start` 回 None）：開兩份只會得到一樣的結果，只跑一份。

只換「哪一種材料」，不換厚度：起點的厚度與空腔是那一種樣板本身的值，第 2 份要從別的厚度開始得在命令列多一格起點，
這一步沒做（見 #2081 的預覽回報）。替身格子不看材料，兩份共用同一份替身。
"""
from __future__ import annotations

from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, is_fixed_target
from aosr.gui.gradient_plan import SearchPlan


def _next_family(current: str | None, usable: list[str]) -> str | None:
    """``usable`` 照設定檔順序；排在 ``current`` 後面的第一個（到底從頭數），沒有別的回 None。"""
    if current in usable:
        index = usable.index(current)
        others = usable[index + 1:] + usable[:index]
    else:
        others = [item for item in usable if item != current]
    return others[0] if others else None


def _surface_second(surface: str, preset: str | None, plan: SearchPlan, settings: MaterialGradientSettings) -> str | None:
    targets = plan.allowed.get(surface)
    unusable = {line.target for line in plan.depth_targets.get(surface, ()) if not line.usable}
    usable = [item.id for item in settings.family if (targets is None or item.id in targets) and item.id not in unusable]
    family = None if preset is None else settings.family_of(preset)
    picked = _next_family(None if family is None else family.id, usable)
    if picked is not None:
        return settings.family_by_id(picked).template_preset
    if preset is not None and (targets is None or NONE_TARGET in targets):
        return None
    return preset


def _has_fixed(plan: SearchPlan) -> bool:
    return any(is_fixed_target(target) for targets in plan.allowed.values() for target in targets)


def no_second_reason(plan: SearchPlan) -> str:
    """為什麼沒有第 2 份（:func:`second_start` 回 None 時）給人看的一句。"""
    return "可用清單有指定成品" if _has_fixed(plan) else "沒有別的材料可換"


def second_start(plan: SearchPlan, settings: MaterialGradientSettings) -> tuple[str | None, ...] | None:
    """第 2 份的起跑樣板（跟 ``plan.presets`` 同順序；固定面照 None）；沒有一面換得了回 None。規則見本模組說明。"""
    if _has_fixed(plan):
        return None
    second = {surface: (preset if mode != "search" else _surface_second(surface, preset, plan, settings))
              for surface, mode, preset in zip(plan.surfaces, plan.modes, plan.presets, strict=True)}
    first = dict(zip(plan.surfaces, plan.presets, strict=True))
    for lead, partner in plan.ties:
        if second[lead] != second[partner]:
            second[lead], second[partner] = first[lead], first[partner]
    result = tuple(second[surface] for surface in plan.surfaces)
    return None if result == plan.presets else result


def second_view(plan: SearchPlan, settings: MaterialGradientSettings) -> dict[str, object]:
    """開跑預覽給畫面的那一格（兩張卡以上才給）：每一面第 1、第 2 份從哪一種材料開始（家族代號、``none``＝不貼；
    固定面是 None）；沒有第 2 份時是 None（畫面講「沒有別的材料可換，只跑一份」）。"""
    second = second_start(plan, settings)

    def family(preset: str | None, mode: str) -> str | None:
        if mode != "search":
            return None
        found = None if preset is None else settings.family_of(preset)
        return NONE_TARGET if found is None else found.id

    if second is None:
        return {"second_start": None}
    return {"second_start": {"first": [family(preset, mode) for preset, mode in zip(plan.presets, plan.modes, strict=True)],
                             "second": [family(preset, mode) for preset, mode in zip(second, plan.modes, strict=True)]}}
