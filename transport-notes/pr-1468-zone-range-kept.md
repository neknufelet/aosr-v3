<!-- claude-projects-attribution: {"github_login":"neknufelet"} -->
_Requested by **KKT** · [project thread](https://claude.ai/code/project/chan_01DMuoeWr3V8H3rcPnjYFtrH?thread=cmsg_01DMuoeWr3V8H3rcPnjYFtrHFH3T1TVq5FYaFkmbCNo6NE)_

Part of #1468.

## 修了什麼（Astra 再審 #1473 r1-6「填 25 cm 變 30 cm」）
- 老闆 12-02 拍板：分區頁小框裡親手改過的範圍要記住，跟材料頁一樣也記。
- 修前「跟材料頁一樣就不寫」：之後材料頁從 25 cm 放寬到 30 cm，這一區悄悄跟著變 30 cm。
- 現在 `zone_overview.js` 的 `plannedRanges` 這樣寫：
  - 改過的那一格一律記下。
  - 已經記過的照舊留著。
  - 沒改過、也沒記過的照舊跟材料頁走。例如只改棉厚，就不寫空腔。
- 原本寫死「改回跟材料頁一樣就拿掉」的那一題考卷，照老闆的決定改成「記下親手填的數字」：`test_gui_zone_range_browser.py::test_a_range_typed_back_to_the_material_page_is_kept_as_typed`。修前紅（那一區的 ranges 被整格拿掉），修後綠。

## 左右對稱的一對一起記（第二顆提交）
- 上面這個決定帶出一個陷阱：左右對稱開著時，點一區只會連帶選到畫的框的對面；自動補的區、整面牆只選到一邊。只改一邊的範圍，畫面上兩邊看起來一樣，那一對卻因為「兩區可調的範圍不一樣」拆開各自調。
- 現在只改一邊時，對面那一區整份照寫這一邊套用後的範圍（對面清單裡有的那幾種），回話點名對面也改了（`zone_overview.js` 的 `mirroredRanges`）。
- 對面只認兩種：已經配成的一對；或位置對上、只差在範圍而沒配成的一對（伺服器多給一格 `ranges_differ`，而且兩區的清單、最深一樣）。別的設定不同、開跑前檢查沒過的不碰，那是人自己設的。
- 對面那一區也一起交給套用前的範圍檢查，紅了照講是「左右對稱的另一半」。
- 套用前先等最新的配對判決；等的時候換了選區、改了小框、換了方案或切了牆就不套用，等不到就照講、不只寫一邊。
- 考卷（修前都紅）：`test_a_range_on_one_whole_wall_of_a_pair_is_written_on_its_mirror_too`、`test_a_pair_split_only_by_ranges_is_mended_and_one_split_by_lists_is_left_alone`。

## 審查
- 第一顆提交：獨立一位看過，沒有擋合併的問題。
- 第二顆提交：兩輪獨立審查，共找到 13 條。
  - 修了 9 條：寫出空範圍被伺服器拒、等判決不夠久、等的時候換了選區、開跑前檢查沒過的那對也被改、門窗、拿畫面舊資料當底、θ 上下界跟範圍共用同一句、只寫改過的那幾種、全部取消選取時出錯。
  - 其餘是建議，記到 #1468。

## 留給 #1468
1. 只改空腔時，棉厚一起記成材料頁現在的值：棉厚是必填格。之後材料頁放寬棉厚，這一區不跟；材料頁收窄，這一區會標紅。
2. 沒記過的區，格子裡已經顯示 25，再打一次 25 不算改，就不會記。
3. 配對判決本身失敗（不是還在路上）時，只改一邊照舊只寫一邊。
4. 對面那一區的範圍紅了會擋住這一邊的套用；照講是哪一區，但沒說怎麼辦。

## 本機驗證（雲端 verify 才算數）
- 第一顆：範圍、分區頁、對稱、做法、02 開跑頁 13 支考卷，205 題：204 過。沒過的那 1 題是 `test_gui_search_start_ia02_browser.py::test_new_room_waits_for_a_cloud_edit_that_is_still_saving`，換頁時序，跟範圍無關；單獨重跑兩次都過。
- 第二顆：範圍、分區頁、對稱、鏡像切框 9 支考卷，203 題全過。前一輪有 1 題 `test_gui_zone_mirror_draw_browser.py::test_move_resize_delete_preserve_other` 在滿載時等切框回覆逾時，單獨重跑兩次都過，跟範圍無關。
- ruff、mypy 綠。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
