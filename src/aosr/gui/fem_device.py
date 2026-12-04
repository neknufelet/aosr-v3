"""網頁開的低頻有限元素計算用哪個裝置（#1639，老闆 12-04「預設顯卡；顯卡不能用就報錯；選處理器要多核心」）。

整個網頁一個設定：預設照進階參數清單的 ``fem.device``（顯卡），在「所有參數」頁可以改成處理器，改了寫進資料夾的
``fem_device.json``，之後開的每一件（算這間房、搜房型、找擺位與擺位穩定度、自訂房間）都照它；模態檢查一律處理器多核。
父行程用 :func:`aosr.runtime.child_process_env` 的 ``fem=`` 把兩格交給子行程，子行程不會自己猜。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Final, cast

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.gui.params_view import advanced_text
from aosr.reporting.fem_devices import FemStage, fem_cores
from aosr.runtime import FemCompute, FemDevice

SETTING_FILE: Final = "fem_device.json"
DEVICES: Final = ("gpu", "cpu")


class FemDeviceSetting:
    """讀寫網頁那一個設定；沒存過就是清單上的預設。"""

    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / SETTING_FILE

    @staticmethod
    def default() -> FemDevice:
        value = advanced_text("fem.device")
        if value not in DEVICES:
            raise ValueError(f"進階參數 fem.device 只收 gpu 或 cpu，清單上是 {value!r}")
        return cast(FemDevice, value)

    def device(self) -> FemDevice:
        """存過的值；檔案壞了或寫了看不懂的字就停，不悄悄當成預設。"""
        if not self.path.exists():
            return self.default()
        document = json.loads(self.path.read_text(encoding="utf-8"))
        value = document.get("device") if isinstance(document, dict) else None
        if value not in DEVICES:
            raise ValueError(f"{self.path} 的 device 只收 gpu 或 cpu，讀到 {value!r}")
        return cast(FemDevice, value)

    def set(self, device: object) -> FemDevice:
        if device not in DEVICES:
            raise ValueError("裝置只收 gpu（顯卡）或 cpu（處理器）")
        chosen: FemDevice = device
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False,
                                         suffix=".tmp") as stream:
            json.dump({"device": chosen}, stream)
        Path(stream.name).replace(self.path)
        return chosen

    def compute(self, stage: FemStage) -> FemCompute:
        """低頻有限元素（算這間房、搜尋、自訂房間）交給子行程的那兩格；核心數照規定表那一段（選處理器時才用得到）。"""
        return FemCompute(self.device(), fem_cores(stage))

    @staticmethod
    def modal() -> FemCompute:
        """模態檢查沒有顯卡路線：一律處理器，核心數照規定表。"""
        return FemCompute("cpu", fem_cores("modal_check"))


def fem_device_routes(setting: FemDeviceSetting) -> list[Route]:
    async def read(request: Request) -> Response:
        return JSONResponse({"device": setting.device(), "default": setting.default(), "cpu_cores": fem_cores("room_run_fem")})

    async def write(request: Request) -> Response:
        try:
            body = await request.json()
            chosen = setting.set(body.get("device") if isinstance(body, dict) else None)
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"device": chosen, "default": setting.default(), "cpu_cores": fem_cores("room_run_fem")})

    return [Route("/api/fem-device", read), Route("/api/fem-device", write, methods=["POST"])]
