"""網頁回應的快取規則（#1181、#2261）。

網頁與靜態檔原本只帶 ``etag``／``last-modified``，瀏覽器照自己猜的期限沿用舊檔：合併、重開網頁之後，
老闆打開看到的還是舊的 js（11-15「我看還是舊的葉面阿」）。GET 回應沒自己設 ``Cache-Control`` 的一律
``no-cache``（每次先回伺服器問）；已經設成 ``no-store`` 的 API 照舊。

每次都問、但沒改就不用重傳：:class:`FileDelivery` 讓所有從檔案送出去的頁面與靜態檔（``FileResponse``，不管哪一支模組回的）
帶內容算出來的 ``ETag``，瀏覽器手上那一份還是同一個內容就回 304；要傳的時候對方收 gzip 就壓過再傳。檔案每次都重讀，
改一個字 ``ETag`` 就變，不靠修改時間；留著的只有「這個內容壓好的樣子」。
"""
from __future__ import annotations

import gzip
import hashlib
from collections import OrderedDict
from threading import Lock
from typing import Final

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# 頁面與靜態檔合計一百出頭；多留一些給開著伺服器改檔時的新舊兩版。
PACKED_KEPT: Final = 256
# 比這還小的檔壓了省不到一個封包。
PACK_MIN_BYTES: Final = 500
_TEXT_TYPES: Final = ("text/", "application/javascript", "application/json", "image/svg+xml")


def ask_every_time(request: Request, response: Response) -> Response:
    """GET 回應沒設 ``Cache-Control`` 的補 ``no-cache``，其餘原樣回。"""
    if request.method == "GET" and "cache-control" not in response.headers:
        response.headers["Cache-Control"] = "no-cache"
    return response


def takes_gzip(accept_encoding: str) -> bool:
    """對方收不收 gzip；``q=0`` 是明講不收，沒點名 gzip 才看 ``*``。"""
    weights: dict[str, float] = {}
    for part in accept_encoding.split(","):
        name, _, options = part.partition(";")
        weight = 1.0
        for option in options.split(";"):
            key, _, value = option.partition("=")
            if key.strip().lower() == "q":
                try:
                    weight = float(value)
                except ValueError:
                    weight = 0.0
        weights[name.strip().lower()] = weight
    return weights.get("gzip", weights.get("*", 0.0)) > 0


def same_etag(if_none_match: str, etag: str) -> bool:
    """瀏覽器帶來的那幾個標記裡有沒有現在這一個（照規格用弱比較：不看 ``W/``）。"""
    asked = [item.strip().removeprefix("W/") for item in if_none_match.split(",")]
    return "*" in asked or etag.removeprefix("W/") in asked


class FileDelivery:
    """從檔案送出去的 GET 200：補內容 ``ETag``、相同回 304、收 gzip 就壓。其他回應（API、分段下載、錯誤）一個位元組都不動。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._packed: OrderedDict[str, bytes] = OrderedDict()
        self._lock = Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "GET":
            await self.app(scope, receive, send)
            return
        held: Message | None = None  # 是檔案回應：開頭先扣著，等整個檔收完才知道 ETag
        body = bytearray()

        async def deliver(message: Message) -> None:
            nonlocal held
            if message["type"] == "http.response.start" and _from_file(message):
                held = message
            elif held is None or message["type"] != "http.response.body":
                await send(message)
            else:
                body.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    await self._send_file(Headers(scope=scope), held, bytes(body), send)

        # 有些伺服器准應用程式只交路徑、自己去讀檔：那樣這裡就看不到內容，所以不往裡面傳這一項。
        extensions = {name: value for name, value in (scope.get("extensions") or {}).items() if name != "http.response.pathsend"}
        await self.app({**scope, "extensions": extensions}, receive, deliver)

    async def _send_file(self, asked: Headers, start: Message, body: bytes, send: Send) -> None:
        digest = hashlib.sha256(body).hexdigest()
        # 弱標記：壓過與沒壓過是同一份內容、共用一個標記。
        etag = f'W/"{digest[:32]}"'
        headers = MutableHeaders(raw=list(start["headers"]))
        headers["ETag"] = etag
        headers.add_vary_header("Accept-Encoding")
        status = 200
        if same_etag(asked.get("if-none-match", ""), etag):
            status, body = 304, b""
            for name in ("content-length", "content-type", "accept-ranges"):
                del headers[name]
        else:
            if len(body) >= PACK_MIN_BYTES and takes_gzip(asked.get("accept-encoding", "")):
                body = await run_in_threadpool(self._pack, digest, body)
                headers["Content-Encoding"] = "gzip"
                del headers["accept-ranges"]  # 分段下載數的是沒壓過的位元組
            headers["Content-Length"] = str(len(body))
        await send({**start, "status": status, "headers": headers.raw})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    def _pack(self, digest: str, body: bytes) -> bytes:
        with self._lock:
            found = self._packed.get(digest)
            if found is not None:
                self._packed.move_to_end(digest)
                return found
        packed = gzip.compress(body, compresslevel=6, mtime=0)
        with self._lock:
            self._packed[digest] = packed
            self._packed.move_to_end(digest)
            while len(self._packed) > PACKED_KEPT:
                self._packed.popitem(last=False)
        return packed


def _from_file(start: Message) -> bool:
    """``FileResponse`` 送的文字檔：只有它同時帶 ``etag`` 與 ``accept-ranges``。"""
    headers = Headers(raw=start["headers"])
    return (start["status"] == 200 and "etag" in headers and "accept-ranges" in headers
            and "content-encoding" not in headers and headers.get("content-type", "").startswith(_TEXT_TYPES))
