"""#1181：網頁與靜態檔都帶 Cache-Control: no-cache（合併重開後瀏覽器不再沿用舊的 js）；本來就是 no-store 的不被蓋掉。
#2261：每次都問，但沒改就回 304、要傳就壓過再傳；改一個字馬上拿到新的。"""
from __future__ import annotations

import gzip
import os
import shutil
from pathlib import Path

import pytest
from httpx import Response
from starlette.testclient import TestClient
from starlette.types import Receive, Scope, Send

from aosr.gui.app import STATIC, GuiSettings, create_app
from aosr.gui.run_notes import NOTE_DIR, read_note, write_note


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


RUN, ELSEWHERE = "a" * 32, "資料夾外面的字"
# 網址上的每一種「不是計算代號」：往上一層（點與斜線都編碼，客戶端才不會先幫忙整理掉）、空字元、換行、大寫、長短不對。
NOT_A_RUN = ("%2e%2e", "..%2f..%2foutside%2fnote", "%2e%2e%2f%2e%2e%2foutside%2fnote", "%2foutside%2fnote", "..%5coutside", "%00", f"{RUN}%00",
             f"{RUN}%0a", RUN.upper(), RUN[1:], f"{RUN}a", f"{RUN}.json", "a" * 300)


def _tree(root: Path) -> dict[str, bytes | None]:
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))}


def _note_rooms(tmp_path: Path) -> tuple[Path, Path]:
    """資料夾與它外面各一個：外面那個放一份長得跟備註側檔一模一樣的檔。"""
    data, outside = tmp_path / "data", tmp_path / "outside"
    for folder in (data / "results", outside):
        folder.mkdir(parents=True)
    (data / "results" / f"{RUN}.json").write_text("{}", encoding="utf-8")
    for name in ("note.json", f"{RUN}.json"):
        (outside / name).write_text(f'{{"note": "{ELSEWHERE}"}}', encoding="utf-8")
    return data, outside


def _tells_nothing(answer: Response, tmp_path: Path) -> bool:
    """回覆裡沒有外面的字、沒有系統路徑、沒有程式堆疊。"""
    return not any(text in answer.text for text in (ELSEWHERE, str(tmp_path), str(STATIC), "/home/", "Traceback", "site-packages"))


def test_2270_a_made_up_run_code_never_leaves_the_notes_folder(tmp_path: Path) -> None:
    data, outside = _note_rooms(tmp_path)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data)), base_url="http://localhost",
                    raise_server_exceptions=False) as client:
        assert client.put(f"/api/results/{RUN}/note", json={"note": "自己的"}).json()["note"] == "自己的"
        before = _tree(tmp_path)
        for code in NOT_A_RUN:
            for answer in (client.get(f"/api/results/{code}/note"), client.put(f"/api/results/{code}/note", json={"note": "寫到外面"})):
                assert answer.status_code >= 400 and _tells_nothing(answer, tmp_path), (code, answer.status_code, answer.text)
        for code in ("..", "../../outside/note", str(outside / "note"), f"{RUN}\0", f"{RUN}\n", RUN.upper(), ""):
            assert read_note(data, code) == "", code
            with pytest.raises(ValueError, match="^計算代號無效$"):
                write_note(data, code, "寫到外面")
        assert _tree(tmp_path) == before
        # 寫不進去（備註資料夾的位置被一個檔佔住）：說沒有存，不說是哪一條路徑。
        shutil.rmtree(data / NOTE_DIR)
        (data / NOTE_DIR).write_text("", encoding="utf-8")
        refused = client.put(f"/api/results/{RUN}/note", json={"note": "再寫"})
        assert refused.status_code == 500 and refused.json() == {"error": "備註寫不進資料夾，沒有存"}


@pytest.mark.parametrize("linked", ["file", "folder"])
def test_2270_notes_do_not_follow_a_link_out_of_the_data_folder(tmp_path: Path, linked: str) -> None:
    """側檔或整個備註資料夾被換成連到外面的連結：外面的字不上畫面，寫與清空也碰不到外面。"""
    data, outside = _note_rooms(tmp_path)
    notes = data / NOTE_DIR
    if linked == "folder":
        notes.symlink_to(outside, target_is_directory=True)
    else:
        notes.mkdir()
        (notes / f"{RUN}.json").symlink_to(outside / f"{RUN}.json")
    before = _tree(outside)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data)), base_url="http://localhost") as client:
        shown = client.get(f"/api/results/{RUN}/note")
        assert shown.status_code == 200 and shown.json()["note"] == "" and _tells_nothing(shown, tmp_path)
        for text in ("新的一句", ""):
            answer = client.put(f"/api/results/{RUN}/note", json={"note": text})
            assert _tells_nothing(answer, tmp_path) and _tree(outside) == before, text
            # 只有側檔是連結：換掉的是連結，這一句存在自己的資料夾裡；整個資料夾是連結就講沒有存。
            assert (answer.status_code, answer.json().get("note")) == ((200, text) if linked == "file" else (500, None))
            assert client.get(f"/api/results/{RUN}/note").json()["note"] == (text if linked == "file" else "")


def test_2270_static_files_never_come_from_outside_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """靜態檔只照名單給：往上一層、空字元、資料夾裡多出來的連結都是 404，壓縮與 304 那一層也不會替它們開門。"""
    static, elsewhere = tmp_path / "static", tmp_path / "elsewhere.js"
    (static / "vendor" / "uplot").mkdir(parents=True)
    elsewhere.write_text(ELSEWHERE * 200, encoding="utf-8")
    for folder in (static, static / "vendor" / "uplot"):
        (folder / "planted.js").symlink_to(elsewhere)
    monkeypatch.setattr("aosr.gui.app.STATIC", static)
    names = ("planted.js", "%2e%2e", "..%2felsewhere.js", "%2e%2e%2felsewhere.js", "..%2f..%2felsewhere.js", "%2fetc%2fpasswd", f"{'app.js'}%00", "%00", "a" * 300)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "data")), base_url="http://localhost",
                    raise_server_exceptions=False) as client:
        for path in (f"{base}{name}" for base in ("/static/", "/static/vendor/uplot/", "/static/vendor/") for name in names):
            for headers in ({"accept-encoding": "gzip"}, {"if-none-match": "*"}, {"range": "bytes=0-9"}):
                answer = client.get(path, headers=headers)
                assert answer.status_code == 404 and _tells_nothing(answer, tmp_path), (path, headers, answer.status_code)
