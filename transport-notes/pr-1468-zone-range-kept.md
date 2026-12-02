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

## 審查（獨立一位，只讀）
沒有擋合併的問題。下面三條是這個決定本身帶出來的，記到 #1468：
1. **左右對稱的兩區**：一邊親手改回跟材料頁一樣（記了空腔），另一邊沒動（沒記）。現在數字一樣，但以後材料頁改了會分開，所以開跑時這一對會被說「兩區可調的範圍不一樣」。兩邊一起選、一起改，才會一致。
2. **只改空腔時，棉厚一起記成材料頁現在的值**：棉厚是必填格。之後材料頁放寬棉厚，這一區不跟；材料頁收窄，這一區會標紅。
3. **沒記過的區**，格子裡已經顯示 25，再打一次 25 不算改，就不會記。

## 本機驗證（雲端 verify 才算數）
- 範圍、分區頁、對稱、做法、02 開跑頁 13 支考卷，205 題：204 過。
- 沒過的那 1 題是 `test_gui_search_start_ia02_browser.py::test_new_room_waits_for_a_cloud_edit_that_is_still_saving`。這是換頁時序的題，跟這次改的範圍無關，在三個工人滿載時慢了一下；單獨重跑兩次都過。
- ruff、mypy 綠。

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01SK5hVqG8MCuL4dHmXpfxZM
