"""#1181：網頁與靜態檔都帶 Cache-Control: no-cache（合併重開後瀏覽器不再沿用舊的 js）；本來就是 no-store 的不被蓋掉。
#2261：每次都問，但沒改就回 304、要傳就壓過再傳；改一個字馬上拿到新的。"""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from starlette.types import Receive, Scope, Send

from aosr.gui.app import GuiSettings, create_app


def test_pages_and_static_files_ask_the_server_every_time(tmp_path: Path) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost") as client:
        static = [f"/static/{name}" for name in ("zone_modes.js", "app.js", "home.css", "gradient.js")]
        for path in ("/", "/gradient", *static):
            response = client.get(path)
            assert response.status_code == 200, path
            assert response.headers["cache-control"] == "no-cache", path
            assert response.headers.get("etag"), path


def test_no_store_answers_keep_no_store(tmp_path: Path) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost") as client:
        response = client.get(f"/api/searches/{'f' * 32}")
        assert response.status_code == 404 and response.headers["cache-control"] == "no-cache"
        posted = client.post("/api/material-curve", json={})
        assert "cache-control" not in posted.headers  # 只補 GET；POST 照原樣
        listing = client.get("/api/materials")
        assert listing.status_code == 200 and listing.headers["cache-control"] == "no-cache"
        assert client.get("/api/searches").headers["cache-control"] == "no-store"


SCRIPT = f"/static/{'app.js'}"


def _plain(client: TestClient, path: str, **headers: str) -> tuple[int, dict[str, str], bytes]:
    """照網路上傳的原樣拿（測試用的客戶端平常會自己解壓縮）。"""
    with client.stream("GET", path, headers={name.replace("_", "-"): value for name, value in headers.items()}) as response:
        return response.status_code, dict(response.headers), b"".join(response.iter_raw())


def test_2261_static_files_travel_compressed_and_only_when_changed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    static = tmp_path / "static"
    static.mkdir()
    script, text = static / "app.js", "const first = 1;\n" * 200
    script.write_text(text, encoding="utf-8")
    monkeypatch.setattr("aosr.gui.app.STATIC", static)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "data")), base_url="http://localhost") as client:
        code, headers, body = _plain(client, SCRIPT, accept_encoding="gzip, deflate, br")
        assert code == 200 and headers["content-encoding"] == "gzip" and headers["vary"] == "Accept-Encoding"
        assert gzip.decompress(body) == text.encode() and int(headers["content-length"]) == len(body) < len(text) / 5
        assert headers["content-type"].startswith("text/javascript") and headers["cache-control"] == "no-cache"
        for refused in ("identity", "gzip;q=0", "br"):
            code, plain, body = _plain(client, SCRIPT, accept_encoding=refused)
            assert code == 200 and "content-encoding" not in plain and body == text.encode(), refused
            assert plain["vary"] == "Accept-Encoding" and int(plain["content-length"]) == len(text)
        etag = headers["etag"]
        for asked in (etag, etag.removeprefix("W/"), f'"other", {etag}', "*"):
            code, unchanged, body = _plain(client, SCRIPT, accept_encoding="gzip", if_none_match=asked)
            assert code == 304 and body == b"", asked
            assert unchanged["etag"] == etag and unchanged["cache-control"] == "no-cache" and unchanged["vary"] == "Accept-Encoding"
            assert "content-encoding" not in unchanged and "content-length" not in unchanged
        # 同大小、修改時間也搬回原樣的改動：照樣換標記、給新內容。
        stat = script.stat()
        script.write_text(text.replace("first", "again"), encoding="utf-8")
        os.utime(script, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert script.stat().st_size == stat.st_size
        code, changed, body = _plain(client, SCRIPT, accept_encoding="gzip", if_none_match=etag)
        assert code == 200 and changed["etag"] != etag and b"again" in gzip.decompress(body)


def test_2261_every_page_answers_304_and_other_replies_are_left_alone(tmp_path: Path) -> None:
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost") as client:
        # 頁面由好幾支模組各自回檔案，規則只有一份。
        for path in ("/", "/gradient", "/materials", "/search-start", "/searches", f"/static/vendor/uplot/{'uPlot.iife.min.js'}"):
            code, headers, body = _plain(client, path, accept_encoding="gzip")
            assert code == 200 and headers["content-encoding"] == "gzip" and gzip.decompress(body), path
            assert _plain(client, path, accept_encoding="gzip", if_none_match=headers["etag"])[0] == 304, path
        code, headers, _body = _plain(client, "/api/labels", accept_encoding="gzip", if_none_match="*")
        assert code == 200 and "content-encoding" not in headers and "etag" not in headers
        code, headers, body = _plain(client, SCRIPT, accept_encoding="gzip", range="bytes=0-9")
        assert code == 206 and len(body) == 10 and "content-encoding" not in headers
        assert _plain(client, f"/static/{'none.js'}", accept_encoding="gzip", if_none_match="*")[0] == 404


def test_2261_a_server_that_offers_to_read_files_itself_still_gets_the_content(tmp_path: Path) -> None:
    """有些伺服器宣告「只給路徑、我自己讀檔」：照樣交出壓好的內容，不能只剩一個沒有開頭的回應。"""
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path))

    async def offering(scope: Scope, receive: Receive, send: Send) -> None:
        await app({**scope, "extensions": {"http.response.pathsend": {}}} if scope["type"] == "http" else scope, receive, send)

    with TestClient(offering, base_url="http://localhost") as client:
        code, headers, body = _plain(client, SCRIPT, accept_encoding="gzip")
    assert code == 200 and headers["content-encoding"] == "gzip" and gzip.decompress(body)
