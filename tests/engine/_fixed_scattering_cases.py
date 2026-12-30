"""固定材料與換材料散射考卷共用的材料、前置與斷言。"""
from __future__ import annotations



from aosr.materials.library import FixedEntry
from aosr.materials.scattering import MaterialScattering

CARRIED = MaterialScattering(value=0.85, source='合成考卷：材料庫那一筆帶的散射')


def _fixed_entry(scattering: MaterialScattering | None) -> FixedEntry:
    document: dict[str, object] = {
        'id': 'panel_scatter', 'label': '散射板', 'kind': 'fixed', 'provenance': 'model', 'source': '合成考卷',
        'material': {'kind': 'constant_impedance', 'impedance_pa_s_m': 1646.4}}
    if scattering is not None:
        document['scattering'] = scattering.model_dump(mode='json')
    return FixedEntry.model_validate(document)
