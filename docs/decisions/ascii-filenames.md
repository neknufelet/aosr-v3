---
title: 檔名、路徑、參數一律英文
date_created: 2026-09-09
date_modified: 2026-12-10
status: accepted
kind: governance
supersedes: ""
superseded_by: ""
summary: "檔名、目錄名、CLI 參數、欄位名全部 ASCII 英文；內文（人話、決策紙、錯誤訊息）維持中文。"
---

# 檔名、路徑、參數一律英文

> **現在的決定**：檔名、目錄名、CLI 參數與 TOML／JSON 欄位名一律 ASCII 英文；內文維持中文。
> **拍板**：老闆 2026-09-09 對話拍板，紙上沒留逐字原話（見拍板段）
> **以這幾張為準**：`governance/rules/file-placement-allowlist.toml`

## 問題

清空前 86 個版控檔案有 42 個是中文檔名。`git ls-files` 預設把中文印成 `"\344\270\273..."` 這種逃逸碼，要加 `-c core.quotePath=false` 才看得懂；macOS 的檔名正規化（NFC／NFD，同一個中文字有兩種位元組寫法）是已知地雷。

## 選項

1. 中文檔名，工具設定去配合。
2. 檔名、路徑、參數、欄位名全部英文 ASCII，內文維持中文。

## 決定

選項 2。適用於檔名、目錄名、命令列參數、TOML／JSON 欄位名、CI 的 job 名。內文——規矩卡的人話欄、決策紙、錯誤訊息、註解——維持中文。

## 為什麼

機器要碰的名字用機器最不會出錯的字元集；人要讀的內容用人最快讀懂的語言。兩件事分開，不互相妥協。

## 代價

檔名不再一眼看出中文題目，靠 frontmatter 的 `title` 與內文標題補。macOS 那條地雷未實測（目前全在 Linux），是推測。

## 拍板

老闆，2026-09-09 對話。
