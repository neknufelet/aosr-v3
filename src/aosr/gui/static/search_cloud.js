// 02 右欄「天雲和家具」（#1342 設計稿 IA02）：天雲開關、長 × 寬（公尺）、厚與下緣離天花（公分）；改了就存回方案。
// 天雲的尺寸在這裡定死，03 只指定材料；水平中心不填：搜尋時每一組照自己的喇叭與主位重算（老闆 10-26），
// 開關打開那一刻照方案現在的位置算一次（跟 01 同一條路：/api/input-edit）。沙發、茶几收在第二層，回 01 改。
(() => {
const byId = (id) => document.getElementById(id);
let documentNow = null;   // 這份方案整份（存回去用）
let busy = false;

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
  if (cloud) {
    byId("cloud-width").value = number(cloud.width_m);
    byId("cloud-depth").value = number(cloud.depth_m);
    byId("cloud-thick").value = number(cloud.height_m * 100);
    byId("cloud-gap").value = number((room.Lz - cloud.placement.bottom_center_m[2]) * 100);
  }
  window.drawSearchPlan?.();
  const others = (documentNow.furniture || []).filter((item) => item.kind !== "ceiling_cloud");
  const names = {sofa: "沙發", coffee_table: "茶几", desk: "書桌"};
  byId("furniture-list").textContent = others.length
    ? others.map((item) => `${names[item.kind] || item.kind} ${number(item.width_m)} × ${number(item.depth_m)} m`).join("、")
    : "沒有";
  byId("furniture-back").href = `/?scheme=${encodeURIComponent(window.searchSchemeName() ?? "")}`;
}

async function load() {
  const facts = window.searchFacts?.();
  documentNow = null;
  if (facts) {
    try { documentNow = (await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "GET")).scheme; }
    catch (error) { say(`方案讀不到：${error.message}`, true); }
  }
  render();
}
window.loadSearchCloud = load;
window.searchCloud = () => cloudOf(documentNow);

// 存回方案，再讓頁面重讀這一份（表單照填的留著）；存不了照伺服器講的（算過的方案要回 01 另存新名字）。
async function save(next) {
  if (busy) return;
  busy = true;
  say("存檔中…");
  try {
    await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "PUT", next);
    documentNow = next;
    say("");
    await window.reloadSearchScheme?.();
  } catch (error) {
    say(error.message, true);
  } finally {
    busy = false;
    render();
  }
}

async function flip() {
  if (!documentNow || busy) return;
  const on = !cloudOf(documentNow);
  try {
    const edited = await call("/api/input-edit", "POST",
      {scheme: documentNow, action: on ? "furniture" : "remove_furniture", value: on ? "ceiling_cloud" : "cloud"});
    await save(edited.scheme);
  } catch (error) { say(error.message, true); }
}

function edit() {
  if (!documentNow || busy) return;
  const next = structuredClone(documentNow), cloud = cloudOf(next), room = next.scene.room_m;
  const read = (id) => Number(byId(id).value);
  const values = ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"].map(read);
  if (values.some((value) => !Number.isFinite(value) || value <= 0)) { say("天雲的四格都要填大於 0 的數字", true); return; }
  const [width, depth, thick, gap] = values;
  if (thick >= gap) { say("下緣離天花要比厚度大（天雲上面不能穿過天花）", true); return; }
  Object.assign(cloud, {width_m: width, depth_m: depth, height_m: thick / 100});
  cloud.placement.bottom_center_m[2] = Number((room.Lz - gap / 100).toFixed(4));
  save(next);
}

window.addEventListener("DOMContentLoaded", () => {
  byId("cloud-on")?.addEventListener("click", flip);
  for (const id of ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"]) byId(id)?.addEventListener("change", edit);
});
})();
