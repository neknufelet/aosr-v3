"""歷史位元組控制組使用當時的家族；不重錄經過數值運算的固定答案。"""
from aosr.config.material_gradient import MaterialGradientSettings


def legacy_family_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    document = base.model_dump()
    for index, family in enumerate(document["family"]):
        family.update(thicknesses_m=(0.05, 0.1) if index == 0 else (0.05,),
                      cavity_range_m=(0.0, 0.15), max_total_depth_m=0.15)
    return MaterialGradientSettings.model_validate(document)


def legacy_descent_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """舊小房的投影遮罩控制明給停止門檻 0.5，與現行預設分開。"""
    return legacy_stopping_settings(legacy_family_settings(base))


def before_early_stop_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """拿掉 #2176 才加的單步改善早停門檻：重調的找法與兩個指紋跟加那一格之前逐位相同。"""
    return base.model_copy(update={"retune": base.retune.model_copy(update={"improvement_stop": None})})


def before_150mm_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """拿掉 #2162 才加的 150 mm 那一格合法厚度（還有更晚的 #2176 早停門檻），其餘照現行設定：歷史指紋、標頭的固定摘要
    對這一份仍逐位相同，不重錄。"""
    base = before_early_stop_settings(base)
    return base.model_copy(update={"family": tuple(family.model_copy(update={
        "thicknesses_m": tuple(value for value in family.thicknesses_m if value != 0.15)}) for family in base.family)})


def legacy_stopping_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """舊低頻唯讀標頭保留當時的 0.5、30 步、沒有暖啟動、沒有 150 mm 那一格、沒有單步改善早停與設定指紋，不重錄答案
    （#1073 正式檔改 60 步、#1050 開暖啟動、#2162 加 150 mm、#2176 加早停）。"""
    base = before_150mm_settings(base)
    return base.model_copy(update={'descent': base.descent.model_copy(update={'gradient_norm_stop': 0.5, 'max_steps': 30,
                                                                              'warm_start': False})})
