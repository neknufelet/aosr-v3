// 02 頂列「方案名字 ＋ 房型 第 N 間 · 長 × 寬 × 高 m ▾」（#1342 設計稿 IA02）：這頁用的是 01 哪一間。
// 點開：01 這份方案最近一場搜房型細算的前 5 間（現在這間標出來）、換讀別份方案、回 01 換一間。
// 第幾間是拿方案現在的長寬高去對那幾間（到公分）；對不上（沒搜過或手改過）就只寫長寬高。
(() => {
const byId = (id) => document.getElementById(id);
const metres = (value) => String(Number(Number(value).toFixed(2)));
const size = (lx, ly, lz) => `${metres(lx)} × ${metres(ly)} × ${metres(lz)} m`;
let rooms = [];

async function getJson(path) {
  const reply = await fetch(path, {cache: "no-store"});
  const data = await reply.json();
  if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
  return data;
}

// 01 這份方案最近一場搜房型的前幾間（讀不到就當沒有，頂列照樣寫長寬高）。
async function loadRooms(name) {
  try {
    const listing = await getJson("/api/search-jobs");
    const job = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one && item.search_id)
      .sort((a, b) => b.created_at - a.created_at)[0];
    if (!job) return [];
    const data = await getJson(`/api/search-jobs/${job.job_id}/rooms`);
    return (data.rooms || []).filter((row) => row.room_m);
  } catch { return []; }
}

function draw() {
  const facts = window.searchFacts?.();
  const chip = byId("source-chip");
  if (!chip) return;
  if (!facts) { chip.textContent = "選一份方案 ▾"; byId("ss-scheme-name").textContent = ""; byId("ss-room-size").textContent = ""; return; }
  const room = facts.room_m;
  const same = (row) => ["Lx", "Ly", "Lz"].every((key, index) => Math.abs(row.room_m[index] - room[key]) < 0.005);
  const index = rooms.findIndex(same);
  byId("ss-scheme-name").textContent = window.searchSchemeName();
  // 房間尺寸寫在圖底下（老闆 12-05，同 01）；頂列只留換房型那一顆。
  chip.textContent = `房型${index >= 0 ? ` 第 ${index + 1} 間` : ""} ▾`;
  byId("ss-room-size").textContent = size(room.Lx, room.Ly, room.Lz);
  byId("source-back").href = `/?scheme=${encodeURIComponent(window.searchSchemeName())}`;
  const list = byId("source-room-list");
  list.replaceChildren(...rooms.map((row, at) => {
    const item = document.createElement("li");
    if (at === index) item.setAttribute("aria-current", "true");
    const name = document.createElement("span");
    name.textContent = `第 ${at + 1} 間 · ${size(...row.room_m)}`;
    const db = document.createElement("span");
    db.className = "num";
    db.textContent = Number.isFinite(row.principal_db) ? `${row.principal_db.toFixed(1)} dB` : "";
    item.append(name, db);
    return item;
  }));
  byId("source-rooms").hidden = !rooms.length;
}

let asked = 0;
async function refresh() {
  const facts = window.searchFacts?.();
  const mine = ++asked;
  rooms = facts ? await loadRooms(window.searchSchemeName()) : [];
  if (mine === asked) draw();
}
window.drawSearchSource = refresh;

function toggle(open) {
  const menu = byId("source-menu"), chip = byId("source-chip");
  menu.hidden = !open;
  chip.setAttribute("aria-expanded", String(open));
}
window.openSearchSource = () => toggle(true);
window.addEventListener("DOMContentLoaded", () => {
  byId("source-chip").addEventListener("click", () => toggle(byId("source-menu").hidden));
  document.addEventListener("click", (event) => {
    if (!event.target.closest?.(".ss-source")) toggle(false);
  });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") toggle(false); });
  draw();
});
})();
