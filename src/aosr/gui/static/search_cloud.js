// 02 右欄「天雲和家具」（#1342 設計稿 IA02）：天雲開關、長 × 寬（公尺）、厚與下緣離天花（公分）；改了就存回方案。
// 天雲的尺寸在這裡定死，03 只指定材料；水平中心不填：搜尋時每一組照自己的喇叭與主位重算（老闆 10-26），
// 開關打開那一刻照方案現在的位置算一次（跟 01 同一條路：/api/input-edit）。沙發、茶几收在第二層，回 01 改。
// 喇叭類型（落地／書架，書架再分腳架／桌面）也在這裡改、存回方案（老闆 12-01：喇叭和座位整組搬到 02）；跟天雲排同一條隊。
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

let sayAt = "cloud-message";  // 這一件改動的話講在哪一行：天雲那一塊或喇叭類型底下
function say(text, bad = false) {
  const line = byId(sayAt);
  line.textContent = text;
  line.classList.toggle("notice", bad);
}

function render() {
  drawSpeakerKind();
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
async function save(next) {
  say("存檔中…");
  try {
    await call(`/api/schemes/${encodeURIComponent(window.searchSchemeName())}`, "PUT", next);
    saved += 1;
    documentNow = next;
    say(sayAt === "cloud-message" ? "已存" : "");
    await window.reloadSearchScheme?.();
  } catch (error) {
    say(error.message, true);
  }
  render();
}

const later = (task, where = "cloud-message") => {
  queue = queue.then(() => { sayAt = where; return task(); }).catch((error) => say(error.message, true));
};

// ---- 喇叭與主位現在在哪 ----
// 照搜尋擺法同一套量法（layout.py 的 place）：兩支喇叭離前牆一樣遠、沿前牆對稱在原來的中點兩邊，主位在中點正後方
// 「離前牆＋離喇叭」那麼遠、高度是耳高；周圍座位跟主位一起平移。喇叭高度不動（擺法決定的照擺法）。
const WALL = {x0: [0, 1], xL: [0, -1], y0: [1, 1], yL: [1, -1]};  // 垂直哪一軸、往房內是正還是負
const LEFT = {x0: -1, xL: 1, y0: 1, yL: -1};  // 面向前牆時左手往沿牆那一軸的哪一邊（同 search_plan.js）
function moveLayout({wall, front, spacing, listen, ear}) {
  later(async () => {
    if (!documentNow) return;
    const next = structuredClone(await current());
    const [axis, inward] = WALL[wall], across = 1 - axis, keys = ["x", "y"];
    const room = next.scene.room_m, plane = inward > 0 ? 0 : (axis === 0 ? room.Lx : room.Ly);
    const roles = Object.fromEntries(next.channel_group.channels.map((channel) => [channel.role, channel.speaker_id]));
    const left = next.speakers[roles.left], right = next.speakers[roles.right];
    const middle = (left[keys[across]] + right[keys[across]]) / 2;
    const tidy = (value) => Number(value.toFixed(6));  // 公尺取到微米：不讓 1.2000000000000002 這種尾巴進方案
    const along = tidy(plane + inward * front);
    left[keys[axis]] = along; right[keys[axis]] = along;
    left[keys[across]] = tidy(middle + LEFT[wall] * spacing / 2);
    right[keys[across]] = tidy(middle - LEFT[wall] * spacing / 2);
    const points = next.receiver_set.points, primary = points.find((point) => point.role === "primary");
    const target = [...primary.position_m];
    target[axis] = plane + inward * (front + listen);
    target[2] = ear;
    const shift = target.map((value, index) => value - primary.position_m[index]);
    for (const point of points) point.position_m = point.position_m.map((value, index) => tidy(value + shift[index]));
    await save(next);
  }, "now-message");
}
window.moveSearchLayout = moveLayout;

// ---- 喇叭類型 ----
function drawSpeakerKind() {
  const setup = documentNow?.speaker_setup ?? null;
  for (const button of document.querySelectorAll("#speaker-kind button")) {
    button.setAttribute("aria-pressed", String(setup?.kind === button.dataset.kind));
    button.disabled = !documentNow;
  }
  const mounts = byId("speaker-mount");
  if (!mounts) return;
  mounts.hidden = setup?.kind !== "bookshelf";
  for (const button of mounts.querySelectorAll("button")) button.setAttribute("aria-pressed", String(setup?.mount === button.dataset.mount));
}

// 落地、放桌面的高度由擺法決定：兩支喇叭跟著搬到那個高度（02 沒有座標格可以手改）。
async function followHeight(next) {
  return (await call("/api/input-edit", "POST", {scheme: next, action: "follow_mount_height", value: true})).scheme;
}

// 照 01 同一條路改（/api/input-edit）：沒設過喇叭先設一組代表箱體，再換類型；書架預設腳架，桌面要先有書桌（伺服器講）。
function pickKind(kind) {
  later(async () => {
    if (!documentNow) return;
    let next = await current();
    if (next.speaker_setup?.kind === kind) return;
    if (!next.speaker_setup) next = (await call("/api/input-edit", "POST", {scheme: next, action: "setup", value: true})).scheme;
    next = (await call("/api/input-edit", "POST", {scheme: next, action: "speaker_kind", value: kind})).scheme;
    await save(await followHeight(next));
  }, "speaker-kind-message");
}
function pickMount(mount) {
  later(async () => {
    if (!documentNow) return;
    const base = await current();
    if (!base.speaker_setup || base.speaker_setup.mount === mount) return;
    await save(await followHeight((await call("/api/input-edit", "POST", {scheme: base, action: "mount", value: mount})).scheme));
  }, "speaker-kind-message");
}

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
  for (const button of document.querySelectorAll("#speaker-kind button")) button.addEventListener("click", () => pickKind(button.dataset.kind));
  for (const button of document.querySelectorAll("#speaker-mount button")) button.addEventListener("click", () => pickMount(button.dataset.mount));
  for (const id of ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"]) byId(id)?.addEventListener("change", edit);
});
})();
