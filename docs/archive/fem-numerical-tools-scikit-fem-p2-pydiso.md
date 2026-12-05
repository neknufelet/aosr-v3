---
title: 第七段有限元素採 scikit-fem 組裝、P2 原網格與 pydiso-MKL 雙精度
date_created: 2026-09-14
date_modified: 2026-12-04
status: superseded
kind: governance
supersedes: ""
superseded_by: "fem-numerical-tools-pydiso-cpu-cudss-gpu.md"
summary: "第七段有限元素採 scikit-fem 組裝、P2 二次元素與 gmsh 每波長六格的原網格，中央處理器只用 pydiso-MKL 雙精度稀疏直接解，不設退回；spineax 只記為材料最佳化候選，這一段不進版本庫。"
---

# 第七段有限元素採 scikit-fem 組裝、P2 原網格與 pydiso-MKL 雙精度

## 問題

第七段有限元素開工前，要決定組裝工具、元素與網格密度、中央處理器解法，以及圖形處理器候選現在是否進版本庫。
低頻與 20–250 Hz 的網格量測、中央處理器安裝與多緒速度都已補齊，可以拍板。

## 選項

- **A**：用 scikit-fem（有限元素組裝函式庫）組裝；用 P2（二次元素）配 gmsh（產生網格的工具）每波長 6 格的原網格；中央處理器只用 pydiso-MKL（以 Intel MKL 做稀疏直接解的工具）雙精度，沒有退回；spineax（把 cuDSS 圖形處理器稀疏解法接進 JAX 自動微分計算庫的求解套件）只記為第三階段材料最佳化候選，這一段不進版本庫。
- **B（撤掉）**：其餘同 A，但改用 P1（一次元素）配 0.7 倍網格。20–250 Hz 自我收斂量測中，1/3 八度帶最大差為 1.23 dB 與 1.59 dB，高頻不過；依先前約定不再提 P1，所以撤掉。

## 決定

採選項 A。

- scikit-fem（有限元素組裝函式庫）負責組裝；P2（二次元素）使用 gmsh（產生網格的工具）每波長 6 格的原網格。
- 中央處理器只用 pydiso-MKL（以 Intel MKL 做稀疏直接解的工具）雙精度。解法出錯就報錯，不自動換解法。
- spineax（把 cuDSS 圖形處理器稀疏解法接進 JAX 自動微分計算庫的求解套件）只列為第三階段材料最佳化候選；這一段不進版本庫。
- 第七段開工時，在 `pyproject`（專案依賴表）加入 scikit-fem、pydiso、mkl、gmsh 等數值套件，以及 mkl-devel、meson-python、meson、ninja、cython、setuptools_scm 等編譯依賴。
- pydiso 的建置設定加入 `no-build-isolation-package`（不隔離編譯套件），CI（雲端持續整合）設定 `PKG_CONFIG_PATH=.venv/lib/pkgconfig`（編譯套件查找路徑）。
- 開工前先查上述套件的型別資訊，因為 `type-guard`（型別檢查規矩）沒有逐模組豁免。

## 為什麼

- scikit-fem（有限元素組裝函式庫）與照上一代公式自行組裝只差捨入，並直接提供 P2（二次元素）。
- COMSOL 6.4 壓力聲學文件指出，壓力聲學預設使用 P2（二次元素），最大格子約為 λ/5，換算每波長約 10–12 個節點。P1（一次元素）沒有中間節點，同樣格數的節點不足，而且誤差會隨房間跨過的波長數累積。文件網址：<https://doc.comsol.com/6.4/doc/com.comsol.help.aco/aco_ug_pressure.05.137.html>
- 低頻剛性牆對解析解（上限 2^-10）：同一張每波長 6 格的網格，P1（一次元素）用掉 148%、P2 用掉 1.3%。P1 的 148% 換算只差約 0.013 dB（推算），是契約嚴、不是工程上出事；真正讓 P1 出局的是高頻。
- 20–250 Hz 自我收斂量測中，P2（二次元素）原網格的 1/3 八度帶最大差為 0.06 dB 與 0.04 dB；P1（一次元素）0.7 倍網格為 1.23 dB 與 1.59 dB，因此撤掉 B。
- pydiso（中央處理器稀疏直接解工具）開 8 緒後，每一步與 spineax（圖形處理器求解套件）雙精度差不多快；在 P2（二次元素）需要雙精度的前提下，圖形處理器目前沒有明顯速度優勢。
- 圖形處理器這一段不進版本庫，不是套件版本問題，而是雲端 `verify`（擋合併的驗證工作）跑在沒有圖形處理器的機器。公開版本庫若掛自架 runner（自行提供的執行機），外人 PR（合併請求）的程式可能在自架機上執行，必須先拍觸發權限；規矩歸票 #249，有吸音時單精度是否足夠歸票 #253。

## 代價

- 安裝後的 `.venv`（專案虛擬環境）為 1.2 GB，並多出一組編譯依賴與雲端建置設定。
- P2（二次元素）單核跑正式軸一組 29 點約 42 秒；這是**推算**，算法是 1.43 秒 × 29。
- 20–250 Hz 的高頻比較是同一套程式的自我收斂，只證明網格夠不夠細，不證明公式正確；真值角色照 `docs/decisions/legacy-answers-three-roles.md` 的通則處理。
- pydiso（中央處理器稀疏直接解工具）的多緒結果與單緒結果不逐位元相同，差在捨入等級；要固定執行緒數才可重現。

## 拍板

2026-09-14，老闆在票 #247 回「A」，助理建議 A。票文與拍板紀錄在外部工作區 `~/aosr-v3-work/247-papers/inputs/`；量測證據在 `~/aosr-v3-work/fem-assembly-lab/evidence/`、`~/aosr-v3-work/pydiso-ci-lab/evidence/` 與 `~/aosr-v3-work/cudss-lab/evidence/`，套件版本在 `~/aosr-v3-work/` 底下的 GPU（圖形處理器）版本帳本。
