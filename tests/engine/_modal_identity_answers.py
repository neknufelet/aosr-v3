"""目前模態入口靜態閉包與程式摘要的快取變更偵測答案。

改 CLOSURE 或 CODE_DIGEST 的合併請求，內文要寫明「模態快取作廢」與原因
（每間房重解約 505～564 秒）。這是說明約定，機器不檢查合併請求內文。
只釘程式摘要；執行環境由完整模態身分另行反映，不釘在這裡。
程式摘要使用 ast.dump（語法樹文字），格式跟著 Python 小版本走；換小版本要重錄，
那不算模態變更。
"""

CLOSURE = (
    "aosr", "aosr.config", "aosr.config.fem_lane", "aosr.config.frequency_axis", "aosr.config.paths",
    "aosr.geometry", "aosr.geometry.shoebox", "aosr.geometry.shoebox_mesh", "aosr.physics",
    "aosr.physics.fem_helmholtz", "aosr.physics.fem_modal", "aosr.physics.fem_modal_check",
    "aosr.physics.fem_modal_participation", "aosr.physics.fem_sweep", "aosr.physics.modal_convention", "aosr.reporting",
    "aosr.reporting.import_closure", "aosr.reporting.modal_diagnosis", "aosr.reporting.modal_diagnosis_cache",
    "aosr.reporting.modal_diagnosis_model", "aosr.runtime",
)

PYTHON_MINOR = (3, 12)
# #309 之五甲第二段審查修補：runtime 晚設定核生效值與冷布林讀法改變，實跑重釘；
# #693 已讓不同身分並存。
# #435 模態快取作廢：frequency_axis 加入 48 點搜尋軸，靜態閉包納入整個模組；閉包不變，#693 仍讓新舊快取並存。
# #561 模態快取作廢：共用網格與 P2 模組新增分區；整面數值逐位不變，靜態閉包不變。
# #562 第1段模態快取作廢：共用 fem_helmholtz 模組接逐區組裝；整面矩陣與報表逐位不變，閉包不變。
# #562 第1段修補一模態快取作廢：共用網格模組新增公開分界驗證入口；算法與閉包不變，正式入口重錄。
# #1354 網格前把相鄰牆差不到 1 微米的分界合成一個值：shoebox_mesh 在 modal 閉包裡，程式摘要重錄；沒撞到的分區網格逐位不變。
# #1355 審查修補模態快取作廢：相鄰牆的近分界改成取整到 1 µm 格點（只取整同牆或共邊牆上的近值、不連鎖、不挑代表），
# 公開驗證與建網格共用同一個準備、釘點上限照節點型別；沒撞到的分區網格逐位不變（有主線對照組），閉包不變。
# #1591 模態快取作廢（數字不變）：runtime 加兩支查顯卡的小函式（查顯卡子行程的環境、顯卡有沒有被藏起來），
# 模態閉包裡只動 runtime；實跑重錄，閉包不變，#693 讓新舊快取並存。
# #1639 模態快取作廢（模態數字不變；網頁與搜尋開的模態改用處理器多核，最後幾位會動）：fem_helmholtz 的逐頻迴圈改走新模組
# fem_sweep（閉包多這一支，資料清單不變）、runtime 加裝置設定、modal_diagnosis 照父行程核心數開 PARDISO 緒數（不進鑰匙）；實跑重錄。
# 同一支審查修補：fem_sweep 加顯卡鎖、顯卡後段失敗改報顯卡錯；模態數字不變、閉包不變，實跑重錄。
# 同一支第二輪：fem_sweep 修正目標、形狀對齊、只到收解上限的頻點照實記；模態數字不變、閉包不變，實跑重錄。
# 合主線 #1648：共用修正迴圈至少修一步、殘差為零不除；模態數字不變、閉包不變，實跑重錄。
# 老闆 12-04 高頻改整批算 模態快取作廢（模態數字不變）：模態閉包裡只動 runtime（加逐執行緒的雙精度區段，給高頻早期路用）；
# 閉包不變，實跑重錄，#693 讓新舊快取並存。
# #1753 模態快取作廢：runtime 加子行程編譯快取設定與緒數讀取，更新程式摘要；閉包相同。
# #1468 六戊 模態快取作廢：fem_modal_participation 帶 component_zero 並在近剛性相消時拒收、fem_helmholtz 入口收一維
# numpy 阻抗列、fem_sweep 記等鎖區間；閉包相同，合法輸入的模態數字不變。
# #1783 模態快取作廢：靜態閉包含 shoebox，該模組補判鏡射交線；模態求解程式與閉包相同。
# #1759 模態快取作廢（模態數字逐位不變）：runtime 的 _THREAD_ENV 加入 PJRT_NPROC 釘住 OpenXLA CPU 執行緒池；閉包相同，依正式入口重錄。
# #2080 模態快取作廢（模態數字逐位不變）：runtime 加 select_gpu（指定第幾張顯卡，只寫環境、不碰計算）；閉包相同，依正式入口重錄。
CODE_DIGEST = "04ac65f4af0b75c7d791b580c8db9123bc7161c6670ced713116dc6e864f2bad"

# #693 老闆 2026-10-10 拍：改模態程式之前必須先修 #693（快取鑰匙或路徑納入模態身分，不同版本並存、不互相覆寫）。
# 這是修 #693 之前的模態程式摘要。快取還不能讓兩個身分並存時，模態程式只准是這一份：
# 只重錄上面的 CODE_DIGEST 過不了 test_modal_lookup.py::test_modal_code_change_waits_for_693，要先修 #693。
# 換 Python 小版本時兩個一起重錄（那不算模態變更）。
# #693 已修：兩個身分讀得回來時那道閘門直接放行，這一份只留作歷史，不再比。
PRE_693_CODE_DIGEST = "b6bc3c1019aa393d573ad6cd0487f305189d472ba5c06df726826d740400c6b5"
