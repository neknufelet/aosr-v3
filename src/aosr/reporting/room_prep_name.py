"""房間預備檔的格式版本與檔名（#1974）；搜尋的父行程只要這一支，不必載入求解程式。"""
from __future__ import annotations

import hashlib
import json
from typing import Final

from aosr.physics.report_furniture import FurnitureRecord, calculation_furniture
from aosr.reporting.scheme import Scheme, side_panel_records

# 檔案長相改了就換這個版本：舊檔換了檔名、也過不了檔頭核對，不會被新程式讀成別的東西。
ROOM_PREP_FORMAT: Final = "aosr.room-prep.v1"
ROOM_PREP_SUFFIX: Final = ".roomprep"


def room_prep_name(scheme: Scheme, physics_identity: str) -> str:
    """同一間房、同一組材料、同一組家具規格與同一個物理身分的候選得到同一個檔名。

    只拿來分組與找檔；候選讀檔時還會用自己實際的求解輸入重算鑰匙再核一次。家具跟求解一樣不算椅子，也不看擺在哪裡。
    場景與家具的 JSON 用最短可還原的十進位寫浮點，位元不同文字就不同。
    """
    furniture = [item.model_dump_json(include=set(FurnitureRecord.model_fields))
                 for item in calculation_furniture(scheme.furniture) or ()]
    # 固定側反射板（#2013）的吸音只看尺寸與材質（正面面積），展開後的兩片接在家具後面；沒有側板時清單逐字照舊。
    furniture += [item.model_dump_json(include=set(FurnitureRecord.model_fields)) for item in side_panel_records(scheme)]
    document = [ROOM_PREP_FORMAT, physics_identity, scheme.scene.model_dump_json(), furniture]
    return hashlib.sha256(json.dumps(document, ensure_ascii=False).encode()).hexdigest() + ROOM_PREP_SUFFIX
