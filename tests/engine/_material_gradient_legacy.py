"""歷史位元組控制組使用當時的家族；不重錄經過數值運算的固定答案。"""
from pydantic import BaseModel

from aosr.config.material_gradient import MaterialGradientSettings


def with_retune_rule[H: BaseModel](header: H, settings: MaterialGradientSettings) -> H:
    """手建的帳本標頭（兩本都是）照設定補上重調停止規則那兩格（#2176：早停門檻與步數上限）；設定沒有早停就原樣交回。
    只補這一版標頭有的格子，所以同一批考卷拿到還沒有步數上限那一格的程式上，紅在讀帳本、不是紅在建標頭。"""
    stop = settings.retune.improvement_stop
    if stop is None:
        return header
    rule = {"retune_improvement_stop": stop, "retune_max_steps": settings.retune.steps}
    known = {name: value for name, value in rule.items() if name in type(header).model_fields}
    return type(header).model_validate({**header.model_dump(), **known})


def before_early_stop_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """拿掉 #2176 才加的單步改善早停門檻：重調的找法與兩個指紋跟加那一格之前逐位相同。"""
    return base.model_copy(update={"retune": base.retune.model_copy(update={"improvement_stop": None})})


def before_150mm_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """拿掉 #2162 才加的 150 mm 那一格合法厚度，更晚的兩樣也換回去：#2176 早停門檻、#2208 換樣板時間上限（7200 改 18000 秒，
    Florian 2026-12-27 核准）；其餘照現行設定：歷史指紋、標頭的固定摘要對這一份仍逐位相同，不重錄。"""
    base = before_early_stop_settings(base)
    base = base.model_copy(update={"templates": base.templates.model_copy(update={"max_seconds": 7200})})
    return base.model_copy(update={"family": tuple(family.model_copy(update={
        "thicknesses_m": tuple(value for value in family.thicknesses_m if value != 0.15)}) for family in base.family)})
