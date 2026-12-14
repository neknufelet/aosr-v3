# 考卷挑選原型

從倉庫根目錄執行。工具只讀已提交的 Git 物件，清單一行一檔寫到標準輸出。估時、沒涵蓋的改動和慢速考卷寫到標準錯誤。

```sh
uv run python -m tools.test_picker --base origin/main --head HEAD
uv run python -m tools.test_picker --base origin/main --head HEAD --explain
uv run python -m tools.test_picker --head HEAD --coverage
```

`--head` 可用分支、標籤或提交 SHA。差異起點為 `--base` 與 `--head` 的共同祖先。`--json` 提供三欄清單、完整路徑、舊字樣命中及估時，回測可直接比較各欄。

| 欄 | 會列入的考卷 |
|---|---|
| 對照表 | 改到且仍存在的預設考卷，以及 `mapping.toml` 命中的考卷 |
| 加釘值 | 上一欄加相關釘值考卷。釘值認定沿用 `governance.pin_tests --list` 用的字串與匯入判定，讀取本次 HEAD 的檔案內容。`pin_scope` 定義相關範圍 |
| 加舊字樣 | 上一欄加上還含 GUI 舊字樣的考卷。從 `src/aosr/gui/` 差異取消失的引號文字及 HTML 文字，搜尋 HEAD 的考卷。樣板字串允許插值，短字要求完全相同的引號文字 |

工具按 pytest 預設檔名收 `tests/` 下的 `test_*.py` 與 `*_test.py`。雜湊、匯入和字串搜尋都不執行測試內容。`slow_*.py` 另列為「目前不在任何一層」。舊字樣靠靜態文字比對，間接組成、換行、翻譯或用正規表示式拆開寫的字樣可能漏掉。

## 維持對照表

`mapping.toml` 的 `paths` 與 `tests` 都接受大小寫有別的路徑萬用字元，`*` 可以跨目錄。每條寫有來源與理由。自動區塊看檔名、考卷引用的網頁資源和 Python 匯入，匯入追到 `tests/` 的底線開頭共用夾具。人工區塊記錄同頁、共用資料和釘值範圍。

```sh
picker_table=$(mktemp -t test-picker.XXXXXX)
uv run python -m tools.test_picker.generate --head HEAD > "$picker_table"
git diff --no-index -- tools/test_picker/mapping.toml "$picker_table"
```

產生器保留人工區塊，先輸出候選表供檢查。`--coverage` 的程式範圍包含 `src/`、驗證工具、工作流程、依賴設定、產品卡及本工具相關程式。分開回報沒有預設考卷可接的程式檔，以及沒有被對照表指到的預設考卷。實際改到未涵蓋的程式，選題輸出也會列出警示。

## 耗時來源

`timing.json` 按檔記錄題數、題秒總和與最長單題秒數。兩工人估時取題秒總和除以二與最長單題秒數的較大值。這是以雲端時間估的理想下界，啟動、收集、排隊與本機速度另計。缺資料的檔會逐一列出。可用 `--timing` 指定同格式的收據彙整檔。 [主線 verify 的 9 片 JUnit](https://github.com/neknufelet/aosr-v3/actions/runs/49285075918/attempts/1)
