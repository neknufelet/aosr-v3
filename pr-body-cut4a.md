<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHPWV6d9w9vy8fpAgKHtLR99)_

Part of #1403（第四刀 a：第二階段的單一方案入口收非長方形房間；接在 #1427 後面）。

**物理變更**（長方形那一路數字不變）：帶平面的方案現在能走單一方案入口（`run_scheme`，也就是 `scheme_cli run`），反射、晚期、T20／T30 改走房間殼那幾支。正式重錄了物理身分（`physics_identity_parts`）：閉包加入平面輸入、房間殼鏡像法與晚期、非長方形報表與輸出，資料清單不變。

**發生什麼事**：第一階段（有限元素、搜房型）已經算得了描出來的平面，但第二階段每一路（反射、晚期、路徑表、反射時間窗、平行牆篩檢、評分）都只會算長方形，帶平面的方案在門口擋下。

**改了什麼**
- 平面跟著報表輸入走：`RoomPlan` 從 `reporting/scheme.py` 搬到新的 `physics/report_plan.py`（方案那一層照樣拿得到），`ReportInput` 多一格 `plan`。場景指紋（scene fingerprint）納入平面：長方形拿掉這一個鍵，舊指紋逐位不變；外框一樣、平面不同的兩間房指紋不同。
- 非長方形三路報表（`physics/three_lane_report_plan.py`）：
  - 有限元素用平面網格（第一階段那一支）。
  - 鏡像法逐面鏡射、逐條核可見（房間殼那一支）。
  - 晚期能量與 T20／T30 用房間殼的分格（patch）與形狀因子（form factor）。
  - Eyring、Schroeder 與空氣吸收的平均自由路徑，用平面算的體積與表面積。
  - 只看房間的那幾段每個行程算一次重用（同一間房、同一組材料）：第一個候選約 40 秒，之後每個約 1 秒。
  - 鏡面留存跟長方體一樣用房間合成散射（`shell_geometric_lane` 新增 `retention="room"`）；自訂房間那一頁照舊逐面扣。
  - 晚期衰減：`late_decay.late_decay_from_transfer` 公開，可以逐頻批次算（512 格時太慢）。
- 路徑表、反射時間窗、平行牆篩檢（`physics/plan_report_paths.py`）：
  - 路徑表一列的定義跟長方體同一條。牆名：前後左右與地板天花用外框牆名（x0／xL／y0／yL…），四個角的斜牆用平面的名字（`back_left`…），次序跟長方體一樣從接收點那一側往回列。
  - **反射時間窗的窗外證明**：長方體那條「每一軸鏡像距離不減」在這裡不成立，改用對任何凸房間殼都成立的性質：路徑總長不小於接收點到它每一個中間鏡像源的距離（證明寫在 `shell_paths.shell_window_paths` 的說明）。超過上限的前綴連同底下整支一起剪掉。考卷拿完整路徑表多算一、兩階來對。
  - 平行牆篩檢只收真的平行的那幾對：前後、地板天花一定平行；兩面側牆不平行時，那一軸寫進 `ReflectionScreen.non_parallel_pairs`（新欄，長方體是空的、不輸出）。評分契約改成可以少掉側牆那一對（地板天花一定要在）。斜牆不進篩檢。
- 報表的房間體積用平面算。
- 能力表：`three_lane_report` 加 `plan` 的列。構造、固定、實測三種是 experimental（試驗中），複數與逐頻是 unsupported（不支援，同長方體）。
- 門口：新的 `validation.checked_scheme_inputs`（單一方案入口、`solve_scheme_physics`、`validate_scheme` 用）放行平面，但還不收家具與天雲。其他每一路（搜尋、模態、材料梯度、結果頁）照舊由預設的 `checked_inputs` 擋非長方形；命令列也拒收平面。`scheme_cli run` 帶平面時，結果頁資料這一跑先不存，並照實說。
- 斜牆材質：這一刀先跟它那一側的側牆一樣。KKT 選了「01 頁每面斜牆自己選，預設跟側牆一樣」：格式（`scene.plan.corner_materials`）已交給介面那邊，引擎下一小刀（4a2）收。

**考卷**
- `test_stage_two_plan_room.py`（8 題）：
  - 零切角的平面對長方體（六面阻抗與散射都不同的那一間）：直達、反射、干涉逐帶相對差 < 1e-10；路徑表每一列、時間窗、三對平行牆都對得上；晚期差約 0.5%、T20 約 1.2%，因為分格不同（長方體每面 6×6、房間殼每格約 1 m）。
  - 後兩角切、側牆斜推：六類評分都算得出來，時間窗完整。
  - 時間窗下界對完整路徑表。
  - 指紋分得出兩種平面。
  - 其他入口照舊擋平面。
  - 能力表的列。
- 跟著改：`test_reflections_contract_guards.py`（牆對訊息，另加一題「地板天花不准少」）、`test_report_io_bounds.py`（`plan` 那一格說不出界限的理由）。
- 重匯 `blueprint/schemas/three_lane_report_input.schema.json`。

**給你看的**：專案資料夾 `room-shape-params/plan-stage2-reflections.png`。左邊是長方形，右邊是後兩角切、側牆斜推。圖上是左喇叭到主位的一次牆面反射（橘線撞到斜牆），加上體積、T20、平行牆篩檢收了哪幾對、反射那一類算不算得出來。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVrLNMmzp4fuNFom75n
