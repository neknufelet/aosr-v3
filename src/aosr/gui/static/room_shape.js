/* 01 房間分頁的房型（老闆 12-05：按「自訂」整頁跳走不對）：「自訂」留在 01，只換右欄（上傳、圖層→材料、算低頻／高音）、
   左邊圖框留著，模型還沒讀進來寫「等待匯入模型」；讀進來以後 3D／平面／側面照常切換（伺服器畫好的三張圖），牆面那一張
   只有長方形房才有（門窗住在長方形的四面牆上）。上傳、選材料、算低頻與高音全照 /room-model 那一頁的兩支（room_model.js、
   room_model_high.js），同一批格子搬進 01。換回「長方形」照原本的格子與圖，模型留著，再按「自訂」還在。 */
(() => {
const byId = (id) => document.getElementById(id);
const FIGURES = {"room-3d": "preview", "plan-xy": "rm-plan", "plan-xz": "rm-side"};
let custom = false;

const pressedView = () => document.querySelector("#plan-views [data-view][aria-pressed=true]")?.dataset.view || "room-3d";
const loaded = () => Boolean(byId("model")?.dataset.id);

// 左邊露哪一張：模型還沒讀進來是「等待匯入模型」那一框；讀進來照上面那一排按著的那一顆（沒有對應的圖就 3D）。
function showFigure() {
  const view = FIGURES[pressedView()] ? pressedView() : "room-3d";
  byId("rm-waiting").hidden = loaded();
  for (const [name, id] of Object.entries(FIGURES)) byId(id).hidden = !loaded() || name !== view;
}

// 圖底下那一行：自訂時寫模型的外框長寬高（伺服器量好的），還沒讀進來寫「等匯入」。room_facts.js 的 topRoomSize 先問這裡。
window.customRoomSize = () => {
  if (!custom) return null;
  const size = byId("model")?.dataset.size;
  if (!loaded()) return "等匯入";
  return size ? `自訂模型 ${size} m` : "自訂模型";  // 外殼是空的（檢查會列出來）：沒有外框可量
};

function setShape(shape) {
  const on = shape === "upload";
  custom = on;
  if (shape === "plan") window.setPlanShape?.(true);
  if (shape === "box") window.setPlanShape?.(false);
  if (on) byId("plan-shape").hidden = true;  // 自訂保留方案與六格的值，但不露、也不讓六格改方案
  byId("room-box").setAttribute("aria-pressed", String(shape === "box"));
  byId("room-plan").setAttribute("aria-pressed", String(shape === "plan"));
  byId("room-upload").setAttribute("aria-pressed", String(on));
  byId("fact-room").hidden = on;
  byId("room-model-setup").hidden = !on;
  byId("plan-frame").hidden = on;
  byId("room-model-view").hidden = !on;
  document.querySelector("#plan-views .zoom-views")?.classList.toggle("rm-off", on);
  const wall = byId("view-opening-wall");
  wall.disabled = on;
  wall.title = on ? "自訂房型先沒有牆面圖：門窗只放得在長方形房的牆上" : "門窗在牆上的位置：拖著搬、拉角改大小";
  if (on && !FIGURES[pressedView()]) byId("view-room-3d").click();  // 牆面、聆聽區放大只給長方形房
  // 頁底「確認，算這間房／開始搜房型」與「下一步」算的是長方形那一間：自訂時藏起來，自訂房在右欄按「算低頻／算高音」（home.css）。
  document.body.toggleAttribute("data-custom-room", on);
  if (on) {
    showFigure();
    // 藏著的時候到的高音路徑圖、低頻曲線量不到寬度：換回自訂照現在的寬再畫一次（room_model.js、room_model_high.js 聽 resize）。
    window.dispatchEvent(new Event("resize"));
  } else {
    // 藏著的時候平面圖照樣重畫過（改了家具、搜房型進度），字量不到寬度擺歪：換回長方形兩張都重畫（同 input_steps.js 換步驟）。
    window.drawShownPlan?.();
    window.drawRoom3d?.();
  }
  window.renderTopRoomSize?.();
}

byId("room-box").addEventListener("click", () => setShape("box"));
byId("room-plan").addEventListener("click", () => setShape("plan"));
byId("room-upload").addEventListener("click", () => setShape("upload"));
// 點 3D／平面／側面：room_facts.js 先換好按鈕的按下狀態，這裡跟著換左邊那一張。
byId("plan-views").addEventListener("click", () => { if (custom) showFigure(); });
document.addEventListener("room-model-loaded", () => { showFigure(); window.renderTopRoomSize?.(); });
})();
