"""e4 的設計設定：前牆 x0 四個矩形區、兩面側牆 y0／yL 交給搜尋，准用清單不給（照網頁預設：全部家族與不貼），其餘照網頁預設。"""
import sys
from pathlib import Path

from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.reporting.scheme import Scheme

data_dir = Path(sys.argv[1])
scheme = Scheme.model_validate_json((data_dir / "schemes" / "e4.json").read_text(encoding="utf-8"))
search = ZoneDesign(mode="search")
zones = {"x0": {f"r{r}_c{c}": search for r in range(2) for c in range(2)}, "y0": {"whole_wall": search}, "yL": {"whole_wall": search}}
(data_dir / "designs").mkdir(exist_ok=True)
write_design(data_dir, DesignSettings(scheme_id="e4", zones=zones), scheme)
print((data_dir / "designs" / "e4.json").read_text(encoding="utf-8"))
