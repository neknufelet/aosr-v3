"""六類終點三組數的人看段落；不求值、不改任何結果。"""
from __future__ import annotations

from aosr.gradient.endpoint_six import EndpointSix, SixComparison, SixScores

_LABELS = ('音色平衡', '聆聽區穩定性', '反射與回聲', '殘響', '聲道匹配', '低頻響應（產品頻帶、無代理）')
_SAME_RULER_LABELS = (*_LABELS[:5], '低頻響應（三項低頻尺）')
_AXIS_LABELS = ('低段', '中段', '座位')
OLD_RULER_NOTE = '舊尺：這份終點的搜尋總分用的是舊的低頻分數，跟 02、04 的低頻分數不是同一把，不能互相比'
_NOT_COMPARED = '兩邊的尺不同，不比'


def _number(value: float | None) -> str:
    return '不可估' if value is None else f'{value:.12g}'


def _ruler_differs(full: float | None, reference: float | None, difference: float | None) -> bool:
    """兩邊都有值卻沒有差：那一類兩邊不是同一把尺（#1986 起的低頻）；舊檔存了差就照印。"""
    return difference is None and full is not None and reference is not None


def _old_ruler_comparison(label: str, value: SixComparison, search: str, product: str) -> list[str]:
    rows = tuple(zip(_LABELS, value.reduced.categories, value.full.categories, value.numpy_categories,
                     value.implementation_categories, strict=True))
    differs = any(_ruler_differs(*row[2:]) for row in rows)
    scope, ruler = ('（只算同一把尺的五類）', '，低頻用三項低頻尺') if differs else ('', '')
    lines = [f'  {label}替身誤差：J（含代理、低頻 {search} 的搜尋目標），'
        f'替身 {_number(value.reduced.objective_total)}、完整 {_number(value.full.objective_total)}；'
        f'完整減替身 {_number(value.surrogate_difference)}',
        f'  {label}實作差：product_total（完整聲壓的無代理產品總分、低頻 {product}），'
        f'JAX（雙精度評分）{_number(value.full.product_total)}、numpy（正式六類評分{ruler}）{_number(value.numpy_total)}；'
        f'JAX 減 numpy{scope or " "}{_number(value.implementation_difference)}',
        f'  {label}逐類表：類別｜替身產品代價｜完整產品代價｜numpy（正式評分）代價｜JAX 減 numpy']
    for name, reduced, full, reference, difference in rows:
        compared = _NOT_COMPARED if _ruler_differs(full, reference, difference) else _number(difference)
        lines.append(f'    {name}｜{_number(reduced)}｜{_number(full)}｜{_number(reference)}｜{compared}')
    if value.numpy_unavailable_reason is not None:
        lines.append(f'  {label}numpy（正式評分）不可估：{value.numpy_unavailable_reason}')
    for name, scores in (('替身', value.reduced), ('完整', value.full)):
        lines.append(f'  {label}{name}：proxy（大峰代理）{_number(scores.proxy_db)} dB；'
            f'低頻搜尋目標 {_number(scores.low_frequency_objective)}；J（六類搜尋目標）{_number(scores.objective_total)}；'
            f'product_total（無代理產品合分）{_number(scores.product_total)}')
    notes = value.crossover
    lines.append(f'  {label}：f_s（Schroeder 交接頻率，Hz）{_number(notes.schroeder_frequency_hz)}；'
        f'capped_by_upper_limit（交接超過上限而截斷）{notes.capped_by_upper_limit}；'
        f'殘響頻帶數 {notes.reverberation_band_count}')
    return lines


def _old_ruler_lines(value: EndpointSix) -> list[str]:
    """v5 舊檔照存的數字印：那時搜尋用舊的低頻分數、另混大峰代理，低頻那一格兩邊不是同一把尺。"""
    search = '～'.join(f'{f:g}' for f in value.search_range_hz) + ' Hz'
    product = '～'.join(f'{f:g}' for f in value.product_range_hz) + ' Hz'
    lines = [f'  {OLD_RULER_NOTE}', *_old_ruler_comparison('終點', value.endpoint, search, product), *_old_ruler_comparison('原牆基準', value.baseline, search, product)]
    gain = value.improvement
    for name, scores in (('替身', gain.reduced), ('完整', gain.full)):
        lines.append(f'  改善（原牆減終點，{name}）：J（六類搜尋目標）{_number(scores.objective_total)}；'
            f'product_total（無代理產品合分）{_number(scores.product_total)}；proxy（大峰代理）{_number(scores.proxy_db)} dB')
        lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_LABELS, scores.categories, strict=True))
    lines.append(f'  numpy（正式評分）產品總分改善 {_number(gain.numpy_total)}')
    lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_LABELS, gain.numpy_categories, strict=True))
    return lines


def _axes(scores: SixScores) -> str:
    axes = scores.low_frequency_axes
    if axes is None:
        raise ValueError('這份終點沒有低頻三軸，不能照同一把尺印')
    return '、'.join(f'{name} {_number(value)}' for name, value in zip(_AXIS_LABELS, axes, strict=True))


def _comparison(label: str, value: SixComparison) -> list[str]:
    lines = [f'  {label}替身誤差：總分，替身 {_number(value.reduced.objective_total)}、完整 {_number(value.full.objective_total)}；'
        f'完整減替身 {_number(value.surrogate_difference)}',
        f'  {label}實作差：總分（完整聲壓），搜尋用的算式（JAX）{_number(value.full.product_total)}、'
        f'正式評分（numpy）{_number(value.numpy_total)}；搜尋減正式 {_number(value.implementation_difference)}',
        f'  {label}逐類表：類別｜替身代價｜完整代價｜正式評分代價｜搜尋減正式']
    lines.extend(f'    {name}｜{_number(reduced)}｜{_number(full)}｜{_number(reference)}｜{_number(difference)}'
        for name, reduced, full, reference, difference in zip(_SAME_RULER_LABELS, value.reduced.categories,
            value.full.categories, value.numpy_categories, value.implementation_categories, strict=True))
    if value.numpy_unavailable_reason is not None:
        lines.append(f'  {label}正式評分不可估：{value.numpy_unavailable_reason}')
    lines.extend(f'  {label}{name}：低頻三軸代價 {_axes(scores)}' for name, scores in (('替身', value.reduced), ('完整', value.full)))
    notes = value.crossover
    lines.append(f'  {label}：f_s（Schroeder 交接頻率，Hz）{_number(notes.schroeder_frequency_hz)}；'
        f'capped_by_upper_limit（交接超過上限而截斷）{notes.capped_by_upper_limit}；'
        f'殘響頻帶數 {notes.reverberation_band_count}')
    return lines


def six_endpoint_lines(value: EndpointSix) -> list[str]:
    """基準與終點各列三組數；改善只比較同一定義，正數代表終點較低。舊低頻尺的檔照原來的字印、標明舊尺。"""
    if not value.same_ruler():
        return _old_ruler_lines(value)
    scored = '～'.join(f'{f:g}' for f in value.search_range_hz) + ' Hz'
    lines = [f'  搜尋跟 02、04 用同一把低頻分數（{scored}，三軸相加），下面兩邊直接相減',
             *_comparison('終點', value.endpoint), *_comparison('原牆基準', value.baseline)]
    gain = value.improvement
    for name, total, costs in (('替身', gain.reduced.objective_total, gain.reduced.categories),
                               ('完整', gain.full.objective_total, gain.full.categories),
                               ('正式評分', gain.numpy_total, gain.numpy_categories)):
        lines.append(f'  改善（原牆減終點，{name}）：總分 {_number(total)}')
        lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_SAME_RULER_LABELS, costs, strict=True))
    lines.extend(f'  改善（原牆減終點，{name}）：低頻三軸代價 {_axes(scores)}' for name, scores in (('替身', gain.reduced), ('完整', gain.full)))
    return lines
