"""由目前 physics_identity_parts 程式產生的物理變更偵測答案。

這不是答案正確性的考卷，是「物理變了要看得見」的偵測器。
閉包、資料清單或程式＋資料摘要變了，代表老闆存下的結果要重跑物理，
每份約 6 分鐘。改這三個值的合併請求內文必須寫明「物理變更」與原因。
環境摘要不釘在這裡，套件版本或 Python 版本另由物理身分反映。
"""

from aosr.config.paths import config_path

CLOSURE = (
    'aosr',
    'aosr.config',
    'aosr.config._furniture_records',
    'aosr.config.air_absorption_environment',
    'aosr.config.art_lane',
    'aosr.config.capabilities',
    'aosr.config.construction_environment',
    'aosr.config.directivity_defaults',
    'aosr.config.fem_lane',
    'aosr.config.frequency_axis',
    'aosr.config.furniture_materials',
    'aosr.config.paths',
    'aosr.config.physics_constants',
    'aosr.config.porous_model_ranges',
    'aosr.config.precision_contracts',
    'aosr.config.room_plan',
    'aosr.config.room_shell_import',
    'aosr.config.shell_lane',
    'aosr.config.source_reference',
    'aosr.config.speaker_directivity',
    'aosr.config.three_lane_crossover',
    'aosr.geometry',
    'aosr.geometry.furniture',
    'aosr.geometry.furniture_kinds',
    'aosr.geometry.plan_walls',
    'aosr.geometry.plan_zones',
    'aosr.geometry.report_facts',
    'aosr.geometry.report_furniture',
    'aosr.geometry.report_plan',
    'aosr.geometry.report_source',
    'aosr.geometry.report_surfaces',
    'aosr.geometry.report_validation',
    'aosr.geometry.room_shell',
    'aosr.geometry.room_shell_mesh',
    'aosr.geometry.shell_faces',
    'aosr.geometry.shoebox',
    'aosr.geometry.shoebox_mesh',
    'aosr.geometry.source_axis',
    'aosr.materials',
    'aosr.materials.catalog_absorption',
    'aosr.materials.construction',
    'aosr.materials.construction_models',
    'aosr.materials.furniture_materials',
    'aosr.materials.scattering',
    'aosr.materials.scattering_defaults',
    'aosr.materials.transfer_matrix',
    'aosr.materials.volume_coefficients',
    'aosr.physics',
    'aosr.physics.air_absorption',
    'aosr.physics.amplitude',
    'aosr.physics.amplitude_jax',
    'aosr.physics.compare',
    'aosr.physics.crossover',
    'aosr.physics.fem_batch',
    'aosr.physics.fem_full_pattern',
    'aosr.physics.fem_helmholtz',
    'aosr.physics.fem_sheets',
    'aosr.physics.fem_shell',
    'aosr.physics.fem_sweep',
    'aosr.physics.fem_sweep_systems',
    'aosr.physics.finite_reflector',
    'aosr.physics.fresnel_edge',
    'aosr.physics.furniture_paths',
    'aosr.physics.furniture_scene',
    'aosr.physics.geometric_early_dense',
    'aosr.physics.geometric_early_jax',
    'aosr.physics.geometric_lane',
    'aosr.physics.late_decay',
    'aosr.physics.late_energy',
    'aosr.physics.plan_corner_impedances',
    'aosr.physics.plan_furniture',
    'aosr.physics.plan_layer_materials',
    'aosr.physics.plan_linings',
    'aosr.physics.plan_report_paths',
    'aosr.physics.receivers',
    'aosr.physics.reflection_orders',
    'aosr.physics.reflection_screen',
    'aosr.physics.report_facts',
    'aosr.physics.report_input',
    'aosr.physics.report_io',
    'aosr.physics.report_measured',
    'aosr.physics.report_output',
    'aosr.physics.report_path_output',
    'aosr.physics.report_path_table',
    'aosr.physics.report_zone_seams',
    'aosr.physics.room_path_output',
    'aosr.physics.room_paths',
    'aosr.physics.room_preparation',
    'aosr.physics.shared_normal_rows',
    'aosr.physics.shell_bounce_impedance',
    'aosr.physics.shell_geometric_lane',
    'aosr.physics.shell_late_energy',
    'aosr.physics.shell_paths',
    'aosr.physics.source_directivity',
    'aosr.physics.third_octave_decay',
    'aosr.physics.three_lane_report',
    'aosr.physics.three_lane_report_batch',
    'aosr.physics.three_lane_report_geometry',
    'aosr.physics.three_lane_report_materials',
    'aosr.physics.three_lane_report_plan',
    'aosr.physics.three_lane_report_zones',
    'aosr.physics.totals',
    'aosr.physics.wall_reflections',
    'aosr.physics.wall_surfaces',
    'aosr.reporting',
    'aosr.reporting._fem_slices_core',
    'aosr.reporting.fem_slices',
    'aosr.reporting.furniture_layout',
    'aosr.reporting.physics_stage',
    'aosr.reporting.scheme_inputs',
    'aosr.reporting.validation',
    'aosr.runtime',
    'aosr.scoring',
    'aosr.scoring.channel_group',
    'aosr.scoring.receiver_set',
    'aosr.scoring.scheme',
    'aosr.scoring.side_panels',
)

DATA_FILES = (
    config_path('fem_lane.toml').name,
    config_path('furniture_materials.toml').name,
    config_path('physics_constants.toml').name,
    config_path('porous_model_ranges.toml').name,
    config_path('room_input_bounds.toml').name,
    config_path('room_plan.toml').name,
    config_path('room_shell_import.toml').name,
)

# 程式摘要雜湊的是 ast.dump 的文字，格式跟著 Python 小版本走：直譯器小版本不同時要重錄，那不是物理變更。
PYTHON_MINOR = (3, 12)

# 物理身分變更：#309 之五丙第二批；三路當次構造註記合併存報表、固定輸出省略此欄，材料模型描述補中文辨識名，外推頻點分低高兩段寫；審查修補：固定阻抗描述改成可直接上畫面的中文、外推頻點綱要不重複。
# 出處：之五丙第二批，以正式 physics_identity_parts 實跑重釘；閉包、資料清單與模態摘要不變。
# #309 實測阻抗表：格式、表內外計算、註記與接縫輸出。
# 程式閉包加入接縫報告，能力表新增實測材料列；物理結果需重算。
# #435 物理變更：新增正式擺位搜尋 48 點低頻軸與軸說明；保留 24 點預設與 1 Hz 驗證，舊結果照現有機制標重算。
# #703 物理變更：家具整件原始吸音量加進 Eyring、交接頻率、ART、T20／T30；模態閉包不變。
# #309 施工一：四種面層、背面貼布、流阻來源欄、Komatsu 4,000 放行；正式入口實跑重錄，閉包與檔名清單不變。
# #990 物理變更：新增材料種類「貼在原牆上」（新增層背後接原牆阻抗）；正式入口實跑重錄，閉包與檔名清單不變，既有構造逐位不變。
# #561 物理變更：沿矩形分區切網格、逐區 P2 邊界矩陣與阻抗組裝；閉包與資料清單不變。
# #561 第三步物理變更：鏡像法逐反彈查矩形，按牆與分區計次；整面控制逐位不變。
# 由正式 physics_identity_parts 實算；CLOSURE 與 DATA_FILES 不變，四份家具考卷的模態身分不變。
# #561 第四步：逐區晚期能量、面積等效吸音；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #561 審查修補：分區加權改用權重總和並守凸組合界；正式入口重錄，閉包與資料清單不變。
# #562 第1段物理變更：分區正式報表三路接線、散射與牆對面積加權，有限元素分片保留逐區資料。
# 由正式 physics_identity_parts 重錄；閉包新增 three_lane_report_zones，資料清單不變。
# #562 第1段修補一物理變更：分區實測接縫拒收、第二區構造註記與公開分界入口；正式入口重錄，閉包與資料清單不變。
# #1057 物理變更：晚期一族在家具後加 ISO 9613-1 空氣吸收；正式 physics_identity_parts 重算，閉包加入空氣條件與係數模組。
# #1062 物理變更：晚期衰減曲線 T20／T30 從 256 階改成 512 階；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1066 物理變更（身分換、數字不變）：有限元素分片多一格自己的身分 fem-v1；正式 physics_identity_parts 重算，閉包與資料清單不變；109 原牆注入分片重跑跟 #1062 那份除身分、提交與耗時外逐位相同。
# #1171 物理變更（身分換、既有構造數字不變）：多孔層加骨架壓縮模數與損耗兩格（黏住前面鋼板的 VPR 背襯，骨架彈簧串在板後）；正式 physics_identity_parts 重算，閉包與資料清單不變；改前 24 筆既有材料改後表面阻抗逐位相同。
# #1354 物理變更（身分換、沒撞到的分區網格逐位不變）：網格前把相鄰牆差不到 1 微米的分界合成一個值；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #695 物理變更（身分換、傾角 0 時數字逐位不變）：天雲可前後傾斜，斜面鏡射、反射點與遮擋改在盒子本地座標算；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1400 物理變更（身分換、沒帶分區散射的場景數字不變）：分區可帶自己的散射係數（區→牆→0.1），細軸、密軸、反射篩檢與第三階段六類常數都照它算；正式 physics_identity_parts 重算，閉包加入 materials.scattering，資料清單不變；併主線 #1417（#695 斜天雲）後重算。
# #1403 物理變更：第一階段非長方形房間，方案帶平面、低頻有限元素改走平面描出的房間殼；長方形那一路逐位不變。
# 由正式 physics_identity_parts 重錄；閉包加入平面描法、房間殼與它的網格與有限元素，資料清單加入平面界線與房間殼焊點設定。
# #1403 併主線 #1417（#695 斜天雲）與 #1400（分區散射）後由正式 physics_identity_parts 重錄一次。
# #1403 第三刀（身分換、算法不變）：平面驗證「貼牆算房內」改用平面的長度容差吸收換座標的進位誤差；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1403 第四刀 a 物理變更（長方形那一路數字不變）：第二階段單一方案收非長方形房間，報表輸入帶平面、反射與晚期改走房間殼；
# 正式 physics_identity_parts 重算，閉包加入平面輸入、房間殼鏡像法與晚期、非長方形報表與輸出，資料清單不變。
# #1403 第四刀 a 審查修補物理變更：房間殼鏡像法收牆角同一點連撞兩面（同一鏡像源只留一條，自訂房間那一路也是）、
# 平面房間殼一層一個平面、時間窗剪枝放寬一個長度容差、整面材料放行；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1403 第四刀 a 審查修補二：門口改用平面量、報表替身當長方體；併主線後由正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1403 第四刀 a2 物理變更（沒給斜牆材質時數字不變）：切出來的斜牆可以自己給材料與散射（scene.plan.corner_materials），
# 沒給的跟它那一側的側牆一樣；正式 physics_identity_parts 重算，閉包加入 plan_layer_materials，資料清單不變。
# #1403 第四刀 b 物理變更（沒家具時數字不變）：家具與天雲進非長方形房間，跟長方體那一路同一套家具算法，
# 只把牆面路徑換成房間殼的；正式 physics_identity_parts 重算，閉包加入 plan_furniture，資料清單不變。
# #1403 第四刀 d1 物理變更（沒有矩形分區時數字不變）：非長方形房間收牆面上的矩形分區，房間殼照分區切成子圖層；
# 正式 physics_identity_parts 重算，閉包加入 plan_zones，資料清單不變；審查修補（區界貼牆端的長度容差）後再算一次。
# #1403 第四刀 d2 物理變更（沒有矩形分區時數字不變）：分區進有限元素分片（鑰匙帶分區、求解照分區切網格），區界照網格焊接距離貼牆端，
# 反射篩檢照每一區在平面裡的面積加權；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1355 審查修補物理變更（沒撞到的分區網格數字不變）：長方體網格的相鄰牆近分界改成取整到 1 µm 格點（只取整同牆或共邊牆上的近值），
# 公開分界驗證與建網格共用同一個準備、整數房間尺寸照樣釘點；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1403 回頭審（#1449、#1453）物理變更（身分換、數字不變）：預篩、建檔、反射求解共用同一個離面判定，第一階段擋斜牆自己的材質，
# 斜牆阻抗求值拆成獨立模組（晚期吸音不再進有限元素分片身分）；正式 physics_identity_parts 重算，閉包加入 plan_corner_impedances，資料清單不變。
# #1403 回頭審（#1454、#1458）物理變更（身分換、沒碰到細縫與界線的分區數字不變）：區界併線改成固定先後、平面頂點不動、
# 裁完的面焊接並核整面蓋滿；反射圖照求解命中的區標；有限元素鑰匙固定牆序；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 Astra 回頭審高風險修補（#1311、#1319、#1301）物理變更（一般房間數字不變）：自訂房間殼面朝向要過容差、形狀因子平衡不了就擋、
# 封死隔間後面的材質不算進座位那一區、鏡像源先數再建、晚期面片有上限；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 Astra 再審 #1480 高風險修補物理變更（一般房間數字不變）：隔開後座位那一塊的體積改以留下的取樣點中心為原點
# （平移整間房不再變號）、給了聽位一律核它看得到哪一塊（封在小角落就擋）、併回大面前先核真的平（淺折牆不併）；
# 正式 physics_identity_parts 重算，閉包與資料清單不變。
# 審查修補：併回大面前量一組平不平，改照那一組自己擬合的平面量、容差加上單精度座標的進位（以前被誤拒的房間照常併；
# 不平的那一組照樣不併）；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 Astra 再審 #1470 高風險修補物理變更（沒有區界貼在一起、反射點不在共邊上的分區數字不變）：區界併線不再連鎖拉動
# 互不相接的界線、貼到兩個焊接距離內最近的錨點（比焊接距離還窄的格子整格貼掉、網格建得出來）；反射點落在兩個三角形
# 共邊附近時取真正落在裡面的那一個、正好壓在界線上平手時照圖層名取（不看宣告順序）；房間殼有而網格焊掉的窄區不擋
# 求解；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1480 Astra 再審第一輪第 3、4 條物理變更（每一面散射都一樣時數字不變）：自訂房間逐面扣散射時，早期每次反彈照那一面自己的散射扣
# （不再看晚期權重是不是 0），晚期合成散射改照面積 × 無規入射反射能量加權；三路報表（共用合成散射）不變；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1174 補審物理變更（沒填板厚的舊材料聲學數字不變）：薄板層多一格選填板厚 thickness_m，只算進總深、不進聲學；
# 以上四支（#1493、#1494、#1497、#1500）併成一支後由正式 physics_identity_parts 重算一次，閉包與資料清單不變。
# #1468 物理變更（有貼牆板的自訂房間晚期可見面積與晚期能量會變；共平面分組換了開組順序，長方體外殼這類面積相同的
# 三角形誰先開組跟著換，早期能量末幾位會動，不是數字不變）：
# 自訂房間匯入與晚期能量的中低風險修補——#1301-8 無限大數字拒收、#1301-4 座位與一般喇叭貼造型表面一律擋、#1301-5 射線全擦邊改用廣義繞數判內外、
# #1319-6 散射「全部相同」只比權重大於 0 的圖層、#1319-4 貼牆板遮蔽改算投影重疊面積、#1301-3 共平面分組跟輸入順序無關，加上 wall_numbers 改公開名；
# 正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 審查修補一輪物理變更（沒有整格取樣點都被貼面蓋住、又真的露出一條的格子時晚期數字不變）：M1 寬板窄縫與四周露一圈的
# 大板，取樣點挪進露出來的那一條再算形狀因子；L1 匯入「在造型裡面」那句改白話（只動訊息字）；身分閉包裡這一輪動到的是
# shell_late_energy 與 room_shell 兩支；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 Fable 複查補一輪物理變更（數字不變，只動匯入訊息字）：room_shell「不在房間裡面」「沒有朝向」兩句改白話、新加公開的
# plain_position；身分閉包裡這一輪只動 room_shell；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1591 物理變更（數字不變）：runtime 加兩支查顯卡的小函式（查顯卡子行程的環境、顯卡有沒有被藏起來）；
# 身分閉包裡只動 runtime；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1468 第二步包戊物理變更（實部大於 0 的阻抗算出的吸音率逐位不變；實測表表列之間的內插值末幾位會動）：
# 2-17 純虛數、有限的表面阻抗收下、吸音率 0（原本整件報錯）；2-18 正式雙精度實測表內插照原頻率選段、用 log1p 權重
# （自編每 2 Hz 表最大相對差約 4e-12、內建硬面表約 3e-15）；2-19 單精度搜尋照雙精度原軸判命中（不在身分閉包）；
# 身分閉包裡這一輪動到的是 catalog_absorption 與 construction 兩支，有限元素分片身分跟著換；正式 physics_identity_parts 重算，
# 閉包與資料清單不變。
# 同一支審查修補（會吸音的輸入數字逐位不變）：late_energy 與殼的晚期能量在解之前先查，一個頻率上沒有任何一面會吸音時
# 清楚報錯（原本解奇異矩陣回垃圾數字）；late_family_jax 固定阻抗換算收實部 0、吸音率恰為 0，跟 CPU 同規則。
# 身分閉包裡多動 late_energy、shell_late_energy、late_family_jax；正式 physics_identity_parts 重算，閉包與資料清單不變。
# #1639 物理變更（處理器單緒那一路數字逐位不變）：低頻有限元素四條逐頻分解迴圈改走新模組 fem_sweep（處理器 pydiso 照舊一串呼叫，
# 另有顯卡 cuDSS 單精度＋雙精度修正那一路）；閉包多 fem_sweep 一支，資料清單不變；正式 physics_identity_parts 重算。
# 同一支審查修補（#1645 Codex 第一輪）：fem_sweep 加顯卡鎖、顯卡後段失敗改報顯卡錯；fem_slices 分片記顯卡收解上限。數字不變、閉包不變。
# 同一支第二輪（物理核對）：顯卡修正目標 fem_gpu_refinement_target（2^-40）、修正量對齊形狀、分片記修正目標與只到收解上限的頻點；處理器數字不變、閉包不變。
# 合主線 #1648 時把「至少修一步、殘差為零不除」帶進共用修正迴圈 fem_sweep.refine_to_limit；閉包不變。
# 老闆 12-04 高頻改整批算 物理變更（對舊的逐組逐頻路只差捨入，雙精度最大絕對差約 2e-15）：0.5 Hz 密軸早期路改成
# 全部聲源×座位一次建表、一次編譯的陣列版（新模組 geometric_early_dense，經 geometric_early_jax、amplitude_jax 進閉包）；
# runtime 加逐執行緒的雙精度區段；指向性倍率表與家具路徑三支改整列算（逐位不變）。閉包多三支，資料清單不變；正式重算。
# 同一支審查修補：整批那支改成求解時才載入（物理層載入時不帶 JAX）、補說明文字；閉包不變，重算。
# 第六步 6c-01 物理變更（物理數字不變，只動跟舊答案比對的判官）：compare 與 totals 的超界判定改成差與界線都要是有限數，
# NaN／無限大一律算超界、比例當最壞（原本 NaN 被當成在界內）；身分閉包裡只動 compare、totals；正式 physics_identity_parts 重算，
# 閉包與資料清單不變。
# #1384 物理變更（身分換、數字逐位不變）：構造牆逐角阻抗同材料併起來求一次（密軸早期那一條），角數補到 8、16、32… 幾種長度、
# 構造註記照樣進每一面用到它的牆、共用構造被拒收時訊息講出共用的每一面；閉包與資料清單不變，正式重算。
# #1672 物理變更（身分換、數字逐位不變）：有限元素分片那一路每頻組矩陣改走固定非零位置（新模組 fem_sweep_systems，
# 沿用建替身那一支 fem_full_pattern）；閉包多這兩支，資料清單不變，正式重算。
# #1690 物理變更：非長方形房間的分區收實測表材料（門窗）；閉包與資料清單不變，正式重算。
# H7 物理變更（身分換、以前合法輸入的數字與場景指紋逐位不變）：沒切的角帶斜牆材料不再擋、計算時略過；
# 沒切角又帶斜牆材料的平面照長方形算（effective_plan）；閉包與資料清單不變，接在 #1723 之後的主線正式重算。
# #1446 第 1 條 物理變更（身分換、以前合法輸入的數字與場景指紋逐位不變）：斜牆解鎖實測阻抗表
# （PlanCornerMaterial、measured_seams_by_wall 與 table_seams）；閉包與資料清單不變，正式重算。
# #1753：runtime 加子行程編譯快取設定與緒數讀取，更新程式摘要；閉包與資料清單相同。
# #1468 六戊 物理變更（身分換）：輸入關新擋房外／平面外／非有限座標與零偏移座位（重合另開票）、模態近剛性拒收、殼路徑鏡像源去重改容差
# 連通群、家具零投影鏡面略過、預設散射指紋折回省略；合法輸入的數字逐位不變（旋轉方盒等控制組），閉包與資料清單不變，正式重算。
# #1781 座椅不進物理計算、#1782 分區晚期家具吸音同頻只算一次、#697 材料來源說明更新；閉包與資料清單不變，正式重錄。
# #1783 牆交線補判精確相同的交點、相鄰子帶界共用同一個數；閉包與資料清單不變，正式重算。
# #1807 與 #1808 整批合入後，依正式物理身分入口重錄兩支合成的程式摘要。
# #434 物理變更（身分換、既有能量／分數／名次逐位不變）：報表與分片逐點保留有限元素與鏡像法複數聲壓（實部／虛部）、
# 能力表 source_directivity.outputs 補列 points.geometric_pressure_real／imag、分片混用選配聲壓拒收與索引接合修正；
# 閉包與資料清單不變，依正式 physics_identity_parts 重錄（舊分片與舊第一階段結果需重算物理）。
# 第八批 c 物理變更（Florian 2026-12-12 核准重錄）：#1853 切網格後還原終止／中斷處理器（連同重新套回的 #970）、
# #1848 房型輸入關讀 room_input_bounds.toml（資料清單多一份）、#1444 鏡像源擦牆路徑不再漏收、#1162 fem_lane.toml 註解改指新位置、#1850 斜天雲零接觸帶通用遮擋不貼面；
# 依正式 physics_identity_parts 重錄（舊存的物理結果與低頻快取需重算）。
# #1759 物理變更（數字逐位不變）：runtime 的 _THREAD_ENV 加入 PJRT_NPROC 釘住 OpenXLA CPU 執行緒池；閉包與資料清單不變，依正式 physics_identity_parts 重錄。
# #1974 物理變更（數字逐位不變）：只看房間與材料的求解拆成可共用的一份、單題內逐對重複的查表只算一次；
# 閉包多 room_preparation 與 shared_normal_rows 兩支，資料清單不變，依正式 physics_identity_parts 重錄（舊存的物理結果需重算）。
# #702 物理變更（有家具時數字會變；沒有家具時逐位不變，兩版整份結果比過）：家具反射與遮擋改用板邊菲涅耳係數，逐頻漸變、夾在 1 以下，
# 取代有限尺寸簡化式與「中心線被擋就整條刪」；直達照舊硬判。家具模型代號升第 2 版，路徑表多一格被擋路徑少幾分貝。
# 閉包多 fresnel_edge 一支，資料清單不變，模態身分逐字不變；正式 physics_identity_parts 重錄（舊存的物理結果與替身收據需重算）。
# PR #2002 第 1 輪返工（有家具時數字會變；沒有家具時不碰板邊模組）：同一件家具穿過好幾次改逐次入射各自合成、取擋得最多的那一次；
# 只有明確標明的 0.5 Hz 密軸才補點、相位轉得快的面改逐點直算；v2 讀檔拒收負的分貝。閉包與資料清單不變，模態身分逐字不變；
# 正式 physics_identity_parts 重錄（舊存的物理結果與替身收據需重算）。
# 同一輪返工再補：相位轉得快的面先改用 4、2、1 Hz 節點、整條軸 |W| 可忽略的面照樣補點（三件家具單候選 26 秒 → 19 秒），
# 數字仍在補點誤差上限內；閉包與資料清單不變，正式 physics_identity_parts 重錄。
# PR #2002 第 2 輪（#702）：遮擋交點的 W 先乘離段權重 min(1, L/D)，牆角極短中段不再沿直線伸到房外去擋；
# 閉包與資料清單不變，模態身分逐字不變，正式 physics_identity_parts 重錄（舊存的物理結果與替身收據需重算）。
# 同一輪再補：地板鏡像併段的容差加上極短段方向的捨入誤差上界、併段用最長那段的直線；閉包與資料清單不變，重錄。
# #2000 物理變更（僅重組匯入邊界，全部聲學數值、分數、驗證順序與錯誤訊息逐位不變；指揮 2026-12-18 核准在這一支重錄一次）：
# 有限元素分片身分 fem-v1 的閉包拿掉家具反射、板邊與路徑表一族——報表輸入那一半搬到 report_input、方案關不看家具的那幾段搬到
# scheme_inputs、家具種類搬到 furniture_kinds、反射階數界線搬到 reflection_orders、聲源種類與軸線搬到 source_axis，原模組照舊轉出同名。
# 物理閉包多這 5 支、一支沒少，資料清單不變，模態身分逐字不變；依正式 physics_identity_parts 重錄（舊存的物理結果、低頻分片與替身收據需重算一次）。
# PR #2006 第 1 輪返工（#2000，數字逐位不變）：低頻核心搬到 _fem_slices_core、fem_slices 只留固定先過家具關的門面（呼叫端換不掉），
# fem-v1 從核心算起；物理閉包多 _fem_slices_core 一支、一支沒少，資料清單不變，模態身分逐字不變；依正式 physics_identity_parts 重錄。
# #2013 物理變更（不含側板既有方案與低頻數值逐位不變；modal-v1 逐位不變；#2000 閉包排除清單守住）：方案多一格成對的固定側反射板，
# 展開成左右兩片任意偏角與傾角的盒子進家具反射、遮擋、正面吸音與擺放驗證；物理閉包多 reporting.side_panels 一支、一支沒少，
# 資料清單不變；11 個不含側板的方案（空房、桌、沙發、天雲、斜天雲、切角房、四個面向）主線對分支整份結果拿掉計時後逐位相同。
# 依正式 physics_identity_parts 重錄（舊存的物理結果、低頻分片與替身收據需重算一次）。
# PR #2014 第 1 輪返工（#2013 物理變更，不含側板的方案逐位不變；modal-v1 與 fem-v1 都逐位不變）：喇叭箱體與腳架下方的空間對固定側板
# 改走真實盒對盒（單次驗證也擋）、非長方形房間另報左右側牆淨距；物理閉包一支沒多一支沒少，資料清單不變；依正式 physics_identity_parts 重錄。
# #2020 物理變更（modal-v1 與 fem-v1 都逐位不變）：非長方形房間的反射時間窗補算加光束窗剪枝，切角、斜側牆的房間證得出窗外完整，
# 原本補到第 8 階證不出來的主位變成 complete（反射那一類從算不了變成算得出）；補算列逐條不變、補到的階數與窗外下界可能變。
# 物理閉包一支沒多一支沒少，資料清單不變；依正式 physics_identity_parts 重錄（舊存的物理結果需重算一次；不帶平面的長方體不走這一支、數字逐位不變）。
# #2020 第 1 輪審查返工（modal-v1 與 fem-v1 都逐位不變）：光束窗分批不補齊、容差 0 或座標極大退回距離剪枝、最後一階與接收點在
# 每個平面正面時直線距離剪枝只扣捨入（9 × 7 × 2.4 m 斜牆房等原本證得出的回到 complete）；物理閉包與資料清單不變，依正式 physics_identity_parts 重錄。
# #2020 第 2 輪審查第 1 項（modal-v1 與 fem-v1 都逐位不變）：接收點在某一面背面（房內造型、凹牆）時不宣告窗外下界、每一階都扣容差帳；
# 正式產品 PlanRoom 都是全正面、答案不變；物理閉包與資料清單不變，依正式 physics_identity_parts 重錄。
# #2020 雲端 verify shard-e（modal-v1 與 fem-v1 都逐位不變）：平面凸包建基底的換軸門檻 0.9 改 0.5（避開聽感門檻硬編碼守衛），
# 只換凸包座標的捨入；物理閉包與資料清單不變，依正式 physics_identity_parts 重錄。
# #2026 第一棒物理變更（新增斜牆分區 corner_zones；未切區的方案逐位不變；modal-v1 逐位不變、fem-v1 換）：切角斜牆可切矩形分區，
# 房間殼、有限元素、替身固定圖層、早反射與晚期逐區吃材料；物理閉包一支沒多一支沒少，資料清單不變；未切區切角房 48 項基準
# 主線對分支 43 項逐位相同、其餘只差計時與 repr。指揮 2026-12-20 核准，依正式 physics_identity_parts 重錄
# （舊存的物理結果、低頻分片與替身收據需重算一次）。
# #2026 第一棒雲端回歸（modal-v1 逐位不變、fem-v1 換）：沒有斜牆分區時不再多傳 corner_zones（fem_batch.corner_zone_arguments），
# 引數與數值同主線；物理閉包與資料清單不變。指揮 2026-12-20 再核准，依正式 physics_identity_parts 重錄。
# #2026 R1 修補（modal-v1 逐位不變、fem-v1 換）：斜牆分區的註記與接縫照「角名.區代號」進輸出契約、造殼會併掉的斜牆窄區
# 在方案驗證就擋、左右配對先貼齊房高、空分區等於沒給、外來鑰匙分區列收緊；物理閉包與資料清單不變；未切區 48 項基準對
# 74fff304d 45 項逐位相同、3 項只差計時。指揮 2026-12-20 核准，依正式 physics_identity_parts 重錄。
# #2026 R2 小修（modal-v1 逐位不變、fem-v1 換）：斜牆分區造殼的併線改用平面邊長（不在房間座標重算斜邊長），轉向的房間
# 臨界尾區方案與造殼一致；物理閉包與資料清單不變；未切區 48 項基準對 f1743825d 45 項逐位相同、3 項只差計時。
# 指揮 2026-12-20 核准，依正式 physics_identity_parts 重錄。
# #2067 物理變更（身分換、數字逐位不變）：transfer_matrix 具體值改於 ensure_compile_time_eval 內依實際 JAX 型別驗證，
# 移除已預驗路徑上的 debug.callback 以寫入並命中 JAX 持久化磁碟快取；_gpu_memory_2024_probe.py 16,209 bytes 輸出 0 ULP 逐位不變。
# 閉包與資料清單不變，依正式 physics_identity_parts 重錄（舊存結果需重算／重驗）。
# #2080 物理變更（數字逐位不變）：runtime 加 select_gpu（指定第幾張顯卡，只寫環境、不碰計算）；閉包與資料清單不變，疊在 #2076 之後依正式 physics_identity_parts 重錄。
# #2077 物理變更（fem-v1 不變）：非長方形房與自訂房間的鏡像法，每次反彈照自己的入射角取 Z(f,θ)，跟長方體同一條規矩；
# 閉包多 shell_bounce_impedance 一支，資料清單不變。長方體四種與全固定阻抗／全在表內實測表的切角房，六類與報表改前改後逐位相同，
# 只差計時。Florian 2026-12-24 拍板要改，依正式 physics_identity_parts 重錄（貼了構造的切角房舊存結果需重算、替身收據需重驗）。
# #2167 物理變更（modal-v1 逐位不變、fem-v1 換）：非長方形房貼在原牆上的材料，低頻有限元素改算真的體積（棉是等效流體、側邊裸露、
# 空腔是空氣、布是壓力跳躍介面；沒有體積模型的整塊從網格挖掉），喇叭或座位落在貼材裡改成報錯。閉包多 volume_coefficients、
# plan_linings、fem_sheets 三支，資料清單不變。
# 沒貼材的平面房（四角切、前牆分區、斜牆分區、斜側牆四種）網格、分片鑰匙與低頻聲壓改前改後逐位相同；長方形房與第三階段替身照舊。
# Florian 2026-12-25 核准做法，依正式 physics_identity_parts 重錄（舊存的物理結果與低頻分片需重算、替身收據需重驗）。
# #2167 物理變更（modal-v1 逐位不變、fem-v1 換）：照體積算的多孔層算出負耗散就停下報錯，放行的材料數字不變；閉包與資料清單不變。
# Florian 2026-12-26 拍板要擋，依正式 physics_identity_parts 重錄（舊存的物理結果與低頻分片需重算、替身收據需重驗）。
# #2168 物理變更（modal-v1 逐位不變、fem-v1 換）：長方形房貼在原牆上的材料，低頻有限元素改走 #2167 那一套真的體積（單份、批次、
# 分片與結果頁聲壓場同一支）；閉包與資料清單不變。沒有貼材體積的長方形房（固定阻抗、多層原牆、只有布、各自分區）網格、
# 分片鑰匙、低頻聲壓與聲壓場改前改後逐位相同；第三階段替身照舊。路線由 Florian 拍板（派工單轉錄），依正式
# physics_identity_parts 重錄（貼了材料的長方形房舊存結果與低頻分片需重算、替身收據需重驗）。
# #2168 第一輪審查修補（modal-v1 逐位不變、fem-v1 換）：挖掉的貼材把前面的空氣封死時，那幾個取樣點記成沒有聲壓，不再丟掉整張場；
# 直立牆、地板與天花的區界併線讓出 1e-9 公尺浮點捨入，左右鏡像同一個判定；貼了有厚度的材料、卻窄到會被併掉的分區改成報錯。
# 閉包與資料清單不變；沒有貼材的長方形房逐位不變，平面房只有分區剛好 0.2 毫米寬的會改併法。依正式 physics_identity_parts 重錄
# （低頻分片需重算、替身收據需重驗）。
# #2168 第二輪複審修補（modal-v1 逐位不變、fem-v1 換）：只動聲壓場的取樣點，座位能量一個位元都沒變。本來就在房間外的取樣點照舊報錯、
# 不再記成沒有聲壓；剛好在牆面上、前面有空氣的點照舊取值；全部封死時照回全零。閉包與資料清單不變，依正式 physics_identity_parts
# 重錄（低頻分片需重算、替身收據需重驗）。
# #2238 物理變更（身分換、數字逐位不變；modal-v1 逐位不變、fem-v1 換）：房間殼逐頻組系統矩陣從逐格累加改成整個零件一次寫入，
# 非零位置、算式與疊加次序不變；空殼、真牆（含硬牆）與貼材含布三類切角房整條低頻軸逐位相同。閉包與資料清單不變。
# 「先改切角算法」Florian 2026-12-30（派工單轉錄），依正式 physics_identity_parts 重錄（舊存的物理結果與低頻分片需重算、替身收據需重驗）。
# #2206 第二批 物理變更（只搬檔案位置，算式一行沒動；身分換一次、數字逐位不變；modal-v1 逐位不變、fem-v1 換）：房間、牆面、家具、聲源
# 這些輸入型別下移到 geometry，方案與側牆板的型別下移到 scoring，讀的人直接從新家拿；報表詞彙拆成兩支（通用的下移、能量基準的留在
# 原處），閉包因此多 geometry.report_facts 一支、一支沒少，資料清單不變。Florian 2027-01-02 核准換一次身分（派工單轉錄），
# 依正式 physics_identity_parts 重錄（舊存的物理結果與低頻分片需重算；Florian 說舊資料沒有留）。
CODE_DIGEST = "05554c431fdf7e84825b2b242fc4cf0f1c1c92ca4b380a4097965eddf05cec7e"
