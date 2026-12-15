/* 輸入頁第 1 段「房間和擺位」（#1265）：右卡「這間房現在」一行一件事、平面圖上方切換看哪一張圖、「改…」打開那件事唯一的編輯處。
   - 房間、喇叭、主位、家具四句與姿勢由伺服器排（/api/input-preview 的 room_facts；每改一格都重問，字跟著資料走），這裡照印。
   - 結果那一行跟頁底條同一份狀態（home.js 的 renderInputBars 叫這裡），算好的時間與連結從結果清單那一份來。
   - 總厚度上限（房間預設）與改造前（原方案）兩格住在這張卡裡（以前在立面圖底下的舊做法表，#1265 單元 3 之二第二趟拆了）；值仍記在設計設定（zoneDesign），
     存檔、重開、「這間房貼什麼」那一頁讀的都是同一份。
   - 四張圖疊在同一格、只露一張（不用 display:none：圖上的字靠量寬度躲開彼此，藏起來量不到）。 */
(() => {
const byId = (id) => document.getElementById(id);
// 第 2 段牆那一行的兩顆（#1265 單元 3）也走同一條：打開那一面唯一的編輯處（牆面表單只露選中那一面，elevation.js）。
const EDITORS = {"edit-speakers": "speaker-editor",
                 "edit-original": "original-editor", "edit-wall-original": "wall-original-editor"};
const NOT_FILLED = "還沒填完";

// 「改…」：打開（再按一次收起）那件事唯一的編輯處，焦點放進第一格；不另做一份彈出視窗複製同一批格子。
function toggleEditor(button) {
  const area = byId(EDITORS[button.id]);
  const opening = area.hidden;
  area.hidden = !opening;
  button.setAttribute("aria-expanded", String(opening));
  // 第 2 段牆那一行的兩塊：房間尺寸空著時那一行只因為這一塊開著才留著，關掉就照 wall_section.js 再判一次（設計洞 4 走乙）。
  // 只有輸入頁載這一支，wall_section.js 排在它前面（index.html），一定有（收尾保險行）。
  if (!opening && button.id.startsWith("edit-wall-")) window.refreshWallLine();
  if (!opening) return;
  // 第一個看得到的格子（牆面表單六面都在，只露選中那一面）。
  const first = [...area.querySelectorAll("input:not([disabled]), select:not([disabled]), button:not([disabled])")]
    .find(node => node.getClientRects().length > 0);
  first?.focus({preventScroll: true});
  area.scrollIntoView({block: "nearest"});
}
// 圖框記著現在露哪一張：長寬高三格只在平面圖貼圖邊，其他三張排到圖底下一列（同一組格子，換位置全交給 home.css）。
function showView(name) {
  for (const button of document.querySelectorAll("#plan-views [data-view]"))
    button.setAttribute("aria-pressed", String(button.dataset.view === name));
  for (const drawing of document.querySelectorAll("#plan-drawings .drawing"))
    drawing.classList.toggle("shown", drawing.dataset.view === name);
  byId("plan-frame").dataset.view = name;
  if (name === "room-3d") window.drawRoom3d();
  try { localStorage.setItem(VIEW_KEY, name); } catch { /* 瀏覽器不給存：這一次照樣切 */ }
}
// 看哪一張圖記在這台瀏覽器；沒記過是 3D（設計稿 v45）。
const VIEW_KEY = "aosr-plan-view";
function rememberedView() {
  try {
    const name = localStorage.getItem(VIEW_KEY);
    return document.querySelector(`#plan-views [data-view="${name}"]`) ? name : "room-3d";
  } catch { return "room-3d"; }
}
// 圖下那一行（12-05 從頂列搬來）：長 × 寬 × 高，跟設計稿一樣只寫數字。01 有一邊是範圍時那一邊寫範圍（「4–6」）：方案裡那一格只是
// 範圍裡暫放的一個值，單寫它像是房間已經定了（老闆 12-04：右上角那一行不對）；搜房型時圖上換成搜出來的那一間，就寫那一間。
const sizeText = (value) => String(+value.toFixed(2));
function topRoomSize() {
  const target = byId("top-room-size");
  const custom = window.customRoomSize?.();  // 房型「自訂」（room_shape.js）：寫模型的外框，不寫表單那一間
  if (custom) {
    target.textContent = custom;
    return;
  }
  const searched = window.roomSearchShown?.();
  if (searched) {
    target.textContent = `${searched.label} ${["Lx", "Ly", "Lz"].map(key => sizeText(searched.room_m[key])).join(" × ")} m`;
    return;
  }
  const room = scheme?.scene?.room_m;
  const keys = window.roomPlanDimensionKeys();
  const spans = window.roomRanges?.() || {};
  target.textContent = keys.every(key => Number.isFinite(room?.[key]))
    ? `${keys.map(key => spans[key] ? `${sizeText(spans[key].low)}–${sizeText(spans[key].high)}` : sizeText(room[key])).join(" × ")} m`
    : "";
}

// 房間、喇叭、主位、家具四行與姿勢：伺服器那一份（每次預覽回來都重畫）。
function renderRoomFacts() {
  // 只在 renderInputPreview 收尾叫：那時 inputPreview 一定是 /api/input-preview 的回覆（兩條路都是），伺服器每一份都帶
  // room_facts（input_setup.py :: input_preview）。開頁三種先後量過都不會沒有（#1265 單元 2 審查第 6 條），不另守。
  const facts = inputPreview.room_facts;
  for (const key of ["room", "speakers", "primary", "furniture"])
    byId(`fact-${key}-text`).textContent = facts[key] ?? NOT_FILLED;
  for (const name of Object.keys(inputDefaults?.shortcuts || {}))
    byId(`shortcut-${name}`).setAttribute("aria-pressed", String(facts.posture === name));
  byId("fact-mode-text").textContent = facts.mode ?? "";  // 搜房型照哪個範圍找喇叭和座位（伺服器照模式表寫）
  window.renderCustomMode?.();  // 開著自訂模式（custom_mode.js）：那一顆按下、另兩顆放開、那一句照自訂寫
  // 喇叭那一行的小字只寫短句；長提示（怎麼改、圖怎麼畫）在「改喇叭與擺法」打開的那一塊裡。名字跟那句同一份名稱表。
  topRoomSize();
  window.drawRoom3d();  // 3D 圖跟著表單現在那一份重畫（藏著的時候量不到寬度就不畫，切過去時再畫）
  window.renderRoomRange?.();  // 房型範圍那一排（room_range.js）跟著方案那三格
  window.renderSeatRear?.();  // 座位離後牆至少（seat_rear.js）：換了方案、房間或模式都重核一次
  window.renderRoomSearch?.();
  window.renderInitialMaterials?.();
  window.renderSpeakerSketch?.();  // 頁底搜房型那一組與搜房型結果（room_search.js）
  const setup = scheme?.speaker_setup, names = setup ? speakerSetupNames(setup) : null;
  byId("fact-speakers-kind").textContent = !setup ? "沒設喇叭類型與擺法"
    : names ? `${names[0]}、放${names[1]}（${names[2]}）` : "設了喇叭類型與擺法（中文名沒載到）";
}

// 結果那一行：正在算＞沒算完（兩句都跟頁底條同一份）＞算好的結果（清單裡這一份最新的那一列）＞還沒算過。
// 算好之後又改了（edited：頂條「有改動還沒存」那一份），字後面註明那份結果是修改前的設定算的；結果列自己已經寫
// 「改之前的方案算的」（存著的方案檔在算完之後改過，伺服器的 scheme_text）就不再加，同一件事不講兩次（審查設計洞 1）。
function renderRoomResult(running, failed, reason, edited) {
  const row = byId("room-result"), title = byId("room-result-title"), text = byId("room-result-text"), link = byId("room-result-link");
  const finished = openedId ? (resultRows || []).find(item => item.scheme_id === openedId && runFinished(item)) : undefined;
  const state = running ? "running" : failed ? "failed" : finished ? "done" : "never";
  row.dataset.state = state;
  link.hidden = state !== "done";
  if (state === "running") {
    title.textContent = "正在算";
    text.textContent = `已跑 ${running.elapsed_s} 秒；算完這裡會出現「看結果 ▸」`;
  } else if (state === "failed") {
    title.textContent = "沒算完";
    text.textContent = `${reason}；看頁底的出錯紀錄`;
  } else if (state === "done") {
    title.textContent = "算好的結果";
    text.textContent = (finished.scheme_text ? `${finished.finished_text}，${finished.scheme_text}` : finished.finished_text) +
      (edited && !finished.scheme_text ? "（修改前的設定算的）" : "");
    link.href = finished.result_url;
  } else {
    title.textContent = "還沒算過";  // 狀態只寫狀態：怎麼算看頁底那兩顆就知道（#1265 說明字瘦身）
    text.textContent = "";
  }
}

function originalWords() {
  const chosen = zoneDesign?.original_scheme_id;
  if (!chosen) return "每一面都只有原本的牆（沒指定原方案）";
  return schemeNames.includes(chosen) ? `照「${chosen}」那一份方案` : `照「${chosen}」那一份方案（不在方案清單裡）`;
}
// 正在填的那一格不換掉（立面圖每打一個字都會走 renderZoneTable 重畫，連帶叫到這裡）；字照樣換。
function renderRoomEditors() {
  byId("fact-original-text").textContent = originalWords();
  // 還沒有方案（開頁讀不到範例）時之後的重畫照樣走到這裡（renderInputBars：鎖頁、輪詢都叫它）：沒有方案可改，不擺編輯格。
  if (!scheme) return;
  const original = byId("original-editor");
  original.dataset.stale = String(original.contains(document.activeElement));  // 焦點在裡面：這次不換，離開時補畫
  if (original.dataset.stale === "false") {
    const clear = document.createElement("button"); clear.type = "button"; clear.id = "original-clear"; clear.className = "mini";
    clear.textContent = "清掉（每一面都只有原本的牆）";
    clear.disabled = !zoneDesign?.original_scheme_id;
    clear.onclick = () => {
      const select = byId("original-scheme");
      select.value = "";
      select.dispatchEvent(new Event("change", {bubbles: true}));
    };
    original.replaceChildren(originalSchemeRow(), clear);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  for (const id of Object.keys(EDITORS)) byId(id).addEventListener("click", event => toggleEditor(event.currentTarget));
  for (const button of document.querySelectorAll("#plan-views [data-view]"))
    button.addEventListener("click", () => showView(button.dataset.view));
  const view = rememberedView();
  if (view !== "room-3d") showView(view);
  // 方案清單晚到時焦點正在改造前那一塊裡（renderRoomEditors 那次沒換選單）：焦點離開那一塊就補畫一次（審查設計洞 3）。
  // 等焦點真的落到別處再畫（focusout 當下焦點還沒換過去）。
  byId("original-editor").addEventListener("focusout", event => {
    if (byId("original-editor").dataset.stale === "true" && !byId("original-editor").contains(event.relatedTarget))
      setTimeout(renderRoomEditors);
  });
  byId("original-editor").addEventListener("change", () => {
    byId("fact-original-text").textContent = originalWords();
    byId("original-clear").disabled = !zoneDesign?.original_scheme_id;
  });
});
window.renderRoomFacts = renderRoomFacts;
window.renderTopRoomSize = topRoomSize;
window.renderRoomResult = renderRoomResult;
window.renderRoomEditors = renderRoomEditors;
})();
