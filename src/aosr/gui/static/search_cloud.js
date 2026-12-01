// 02 右欄「天雲和家具」（#1342 設計稿 IA02）：天雲開關、長 × 寬（公尺）、厚與下緣離天花（公分）；改了就存回方案。
// 天雲的尺寸在這裡定死，03 只指定材料；水平中心不填：搜尋時每一組照自己的喇叭與主位重算（老闆 10-26），
// 開關打開那一刻照方案現在的位置算一次（跟 01 同一條路：/api/input-edit）。沙發、茶几收在第二層，回 01 改。
(() => {
const byId = (id) => document.getElementById(id);
let documentNow = null;   // 這份方案整份（存回去用）
let saved = 0;            // 存過幾次：讀檔讀到一半又存了，讀回來的那份就舊了、不用
let queue = Promise.resolve();  // 改動排隊一件一件存，存到一半再改不會被吃掉

const cloudOf = (doc) => (doc?.furniture || []).find((item) => item.kind === "ceiling_cloud") || null;
const number = (value) => String(Number(Number(value).toFixed(3)));

async function call(path, method, body) {
  const reply = await fetch(path, {method, cache: "no-store",
    headers: body === undefined ? {} : {"content-type": "application/json"}, body: body === undefined ? undefined : JSON.stringify(body)});
  let data = {};
  try { data = await reply.json(); } catch { data = {error: `伺服器出錯（狀態 ${reply.status}）`}; }
  if (!reply.ok) {
    const problems = Array.isArray(data.problems) ? data.problems.map((item) => item.text || item).join("；") : "";
    throw new Error(data.error || problems || `狀態 ${reply.status}`);
  }
  return data;
}

function say(text, bad = false) {
  const line = byId("cloud-message");
  line.textContent = text;
  line.classList.toggle("notice", bad);
}

function render() {
  const box = byId("cloud-block");
  if (!box) return;
  box.hidden = !documentNow;
  if (!documentNow) return;
  const cloud = cloudOf(documentNow), room = documentNow.scene.room_m;
  const toggle = byId("cloud-on");
  toggle.setAttribute("aria-pressed", String(Boolean(cloud)));
  byId("cloud-fields").hidden = !cloud;
  if (cloud) {  // 正在打字的那一格不蓋掉
    const fill = (id, value) => { if (document.activeElement !== byId(id)) byId(id).value = number(value); };
    fill("cloud-width", cloud.width_m);
    fill("cloud-depth", cloud.depth_m);
    fill("cloud-thick", cloud.height_m * 100);
    fill("cloud-gap", (room.Lz - cloud.placement.bottom_center_m[2]) * 100);
  }
  window.drawSearchPlan?.();
  window.drawRoom3d?.();
  const others = (documentNow.furniture || []).filter((item) => item.kind !== "ceiling_cloud");
  const names = {sofa: "沙發", coffee_table: "茶几", desk: "書桌"};
  byId("furniture-list").textContent = others.length
    ? others.map((item) => `${names[item.kind] || item.kind} ${number(item.width_m)} × ${number(item.depth_m)} m`).join("、")
    : "沒有";
  byId("furniture-back").href = `/?scheme=${encodeURIComponent(window.searchSchemeName() ?? "")}`;
}

async function load() {
  const facts = window.searchFacts?.(), since = saved;
  if (!facts) { documentNow = null; render(); return; }
  try {
    const fresh = (await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "GET")).scheme;
    if (since === saved) documentNow = fresh;
  } catch (error) {
    // 讀的路上又存好了一次：這一份讀失敗已經不要緊，不准蓋掉後來那一句「已存」。
    if (since === saved) say(`方案讀不到：${error.message}`, true);
  }
  render();
}
window.loadSearchCloud = load;
window.searchCloud = () => cloudOf(documentNow);
window.searchSchemeDocument = () => documentNow;

// 存回方案，再讓頁面重讀這一份（表單照填的留著）；存不了照伺服器講的（算過的方案要回 01 另存新名字）。
let lastFailed = false;
async function save(next) {
  say("存檔中…");
  try {
    await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "PUT", next);
    saved += 1;
    documentNow = next;
    lastFailed = false;
    say("已存");
    await window.reloadSearchScheme?.();
  } catch (error) {
    lastFailed = true;
    say(error.message, true);
  }
  render();
}

let waiting = 0;  // 排著還沒做完的改動件數
const later = (task) => {
  waiting += 1;
  lastFailed = false;  // 只看這一批排著的有沒有存成，不讓更早的一次失敗擋住
  queue = queue.then(task).catch((error) => { lastFailed = true; say(error.message, true); }).finally(() => { waiting -= 1; });
};
// 頂列「開新房間」離頁前先等排隊的存檔做完（Astra 審 12-01 第 6 條：改了天雲按 Tab、重讀還沒回來就按，離頁後排著的那次存檔
// 沒送出去，改的尺寸不見）。沒有排著的回 null（照常走）；有的話等完回 false＝這一次沒存成，留在這一頁讓人看那一句。
window.pendingSaves = () => waiting ? queue.then(() => !lastFailed) : null;

// 每一件改動都從伺服器現在那一份改起（開頁時讀的那份可能已被別的分頁或 01 改過，拿舊的整份存回去會蓋掉）。
async function current() {
  const fresh = (await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "GET")).scheme;
  documentNow = fresh;
  return fresh;
}

function flip() {
  later(async () => {
    if (!documentNow) return;
    const base = await current(), cloud = cloudOf(base);
    if (cloud && cloud.furniture_id !== "cloud") {
      // 不是這一頁開的那片（代號不是 cloud，例如手寫的 cloud_a）：伺服器的關閉只認 cloud，這裡直接從清單拿掉。
      const next = structuredClone(base);
      next.furniture = next.furniture.filter((item) => item.furniture_id !== cloud.furniture_id);
      if (!next.furniture.length) next.furniture = null;
      await save(next);
      return;
    }
    const edited = await call("/api/input-edit", "POST",
      {scheme: base, action: cloud ? "remove_furniture" : "furniture", value: cloud ? "cloud" : "ceiling_cloud"});
    await save(edited.scheme);
  });
}

// 四格照按下那一刻讀（排隊時前一次存完會把格子照存好的那份重填）。
function edit() {
  const values = ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"].map((id) => Number(byId(id).value));
  if (values.some((value) => !Number.isFinite(value) || value <= 0)) { say("天雲的四格都要填大於 0 的數字", true); return; }
  const [width, depth, thick, gap] = values;
  if (thick >= gap) { say("下緣離天花要比厚度大（天雲上面不能穿過天花）", true); return; }
  later(async () => {
    if (!cloudOf(documentNow)) return;
    const next = structuredClone(await current()), cloud = cloudOf(next), room = next.scene.room_m;
    if (!cloud) { render(); return; }
    Object.assign(cloud, {width_m: width, depth_m: depth, height_m: thick / 100});
    cloud.placement.bottom_center_m[2] = Number((room.Lz - gap / 100).toFixed(4));
    await save(next);
  });
}

window.addEventListener("DOMContentLoaded", () => {
  byId("cloud-on")?.addEventListener("click", flip);
  for (const id of ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"]) byId(id)?.addEventListener("change", edit);
});
})();
