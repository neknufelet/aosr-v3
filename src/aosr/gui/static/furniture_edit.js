/* 平面圖上直接擺家具（老闆 12-01 畫布留言）：在平面圖上點一件就選中，拖它是移動、拖四角是改大小、天雲旁邊的小圓點轉 90 度；
   一次走 0.1 m，不拖出房間。放開才把公尺數寫回那一件的數字格（跟手打同一條路：input、change → 自動檢查、存檔），
   圖、3D 都等伺服器排好的那一份再重畫；數字格只當備用。
   不綁頁面：window.furnitureEdit.bind(svg, host) 掛在任何畫了 data-furniture 家具的平面圖上（plan.js 畫完發 plan-drawn），
   host 給方案、面向、寫回的方法；01 的接線在檔尾（02 之後拖書桌、沙發、茶几用同一支）。
   座標：跟著主位的家具（沙發、茶几、書桌）存「主位前方、左方」，天雲存房間座標；這裡只把圖上量到的位移換回去，
   方向照伺服器給的面向（input_setup.py 的 facing），不自己猜。 */
(() => {
const STEP = 0.1, SMALLEST = 0.2, NS = "http://www.w3.org/2000/svg";
const CORNERS = {sw: [-1, -1], se: [1, -1], ne: [1, 1], nw: [-1, 1]};
const round = (value) => Math.round(value * 1e4) / 1e4;
// 白線、底色照頁面那一套（深炭灰）；寫在 style 裡讓 var() 一定生效，沒有那幾個顏色變數的頁面退回定稿的色。
const LINE = "stroke:var(--ink,#e4e5e7)", FILL = "fill:var(--panel,#3a3c41)";
const snap = (value) => Math.round(value / STEP) * STEP;

function node(name, attrs) {
  const item = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
  return item;
}
function bounds(polygon) {
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1]);
  return {x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys)};
}
// 位移夾在房間裡：本來就在房間裡的不准出去；本來就出界的（壞方案）只准往裡挪，不硬拉。
function clampShift(box, dx, dy, room) {
  const fit = (d, low, high, size) => Math.min(Math.max(d, Math.min(0, -low)), Math.max(0, size - high));
  return [fit(dx, box.x0, box.x1, room.Lx), fit(dy, box.y0, box.y1, room.Ly)];
}

function bind(svg, host) {
  let picked = null, drag = null, plan = null, unit = 1;
  const map = () => JSON.parse(svg.dataset.map || "null");
  const screen = (x, y) => { const m = map(); return [m.left + (x - m.u0) * m.scale, m.base - (y - m.v0) * m.scale]; };
  function metres(event) {
    const m = map(), matrix = svg.getScreenCTM();
    if (!m || !matrix) return null;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return [(point.x - m.left) / m.scale + m.u0, (m.base - point.y) / m.scale + m.v0];
  }
  const drawn = (id) => (plan?.furniture || []).find(item => item.id === id);
  const spec = (id) => host.item(id);
  const tilted = (id) => Boolean(spec(id)?.placement?.tilt_deg);
  // 只有房間座標的家具能轉（天雲）；跟著主位的家具朝向跟著人，不另外轉。
  const turnable = (id) => Array.isArray(spec(id)?.placement?.bottom_center_m) && !tilted(id);
  // 寬是沿 x 還是沿 y：天雲照它自己的角度（0、180 度寬沿 x），跟著主位的寬沿聆聽者左右（面向沿 x 時寬沿 y）。
  function widthAlongX(id) {
    const item = spec(id);
    if (Array.isArray(item.placement.bottom_center_m)) return item.placement.yaw_deg % 180 === 0;
    const facing = host.facing();
    return facing ? facing[0] === 0 : true;
  }

  function select(id) {
    if (id && !host.editable(id)) id = null;
    if (id === picked) return;
    picked = id;
    decorate();
    host.selected(picked);
  }
  // 選中那一件畫白框、四角小方塊（拖了改大小）；天雲另外在上緣中間外面畫一顆小圓點（按一下轉 90 度）。
  function decorate(box) {
    svg.querySelector(".furniture-pick")?.remove();
    for (const group of svg.querySelectorAll("g[data-furniture]"))
      group.classList.toggle("picked", group.dataset.furniture === picked);
    const item = picked && drawn(picked);
    if (!item) return;
    const b = box || bounds(item.polygon), pad = 3 * unit, layer = node("g", {class: "furniture-pick"});
    const [left, top] = screen(b.x0, b.y1), [right, bottom] = screen(b.x1, b.y0);
    layer.append(node("rect", {x: left - pad, y: top - pad, width: right - left + 2 * pad, height: bottom - top + 2 * pad,
      fill: "none", style: LINE, "stroke-width": 1.5 * unit, "pointer-events": "none"}));
    if (!tilted(picked)) for (const [name, [sx, sy]] of Object.entries(CORNERS)) {
      const [x, y] = screen(sx < 0 ? b.x0 : b.x1, sy < 0 ? b.y0 : b.y1), size = 9 * unit;
      layer.append(node("rect", {x: x - size / 2, y: y - size / 2, width: size, height: size, "data-furniture-handle": name,
        style: `${LINE};${FILL};cursor:${sx * sy > 0 ? "nesw" : "nwse"}-resize`, "stroke-width": 1.5 * unit}));
    }
    if (turnable(picked)) {
      const middle = (left + right) / 2, reach = top - pad - 16 * unit;
      layer.append(node("line", {x1: middle, y1: top - pad, x2: middle, y2: reach + 5 * unit,
        style: LINE, "stroke-width": unit, "pointer-events": "none"}));
      const knob = node("circle", {cx: middle, cy: reach, r: 5 * unit, "data-furniture-handle": "turn",
        style: `${LINE};${FILL};cursor:pointer`, "stroke-width": 1.5 * unit});
      const tip = node("title", {}); tip.textContent = "轉 90 度"; knob.append(tip);
      layer.append(knob);
    }
    svg.append(layer);
  }

  // 拖到這裡時的新外框（公尺）：移動整塊平移；拖角是那一角跟著走、對角不動，最小 0.2 m。
  function nextBox(state, at) {
    const room = plan.room, b = state.box;
    const dx = snap(at[0] - state.from[0]), dy = snap(at[1] - state.from[1]);
    if (state.mode === "move") {
      const [mx, my] = clampShift(b, dx, dy, room);
      return {x0: b.x0 + mx, x1: b.x1 + mx, y0: b.y0 + my, y1: b.y1 + my};
    }
    const [sx, sy] = CORNERS[state.mode], next = {...b};
    if (sx < 0) next.x0 = Math.min(Math.max(b.x0 + dx, Math.min(0, b.x0)), b.x1 - SMALLEST);
    else next.x1 = Math.max(Math.min(b.x1 + dx, Math.max(room.Lx, b.x1)), b.x0 + SMALLEST);
    if (sy < 0) next.y0 = Math.min(Math.max(b.y0 + dy, Math.min(0, b.y0)), b.y1 - SMALLEST);
    else next.y1 = Math.max(Math.min(b.y1 + dy, Math.max(room.Ly, b.y1)), b.y0 + SMALLEST);
    return next;
  }
  // 新外框換回那一件要寫的值：位移照面向換成前方／左方（天雲直接是房間 x、y），尺寸照寬沿哪一軸換成寬、深。
  function values(id, from, to, resized) {
    const item = spec(id), place = item.placement, out = {};
    const dx = round((to.x0 + to.x1 - from.x0 - from.x1) / 2), dy = round((to.y0 + to.y1 - from.y0 - from.y1) / 2);
    if (resized) {
      const ex = round(to.x1 - to.x0), ey = round(to.y1 - to.y0), alongX = widthAlongX(id);
      out.width_m = alongX ? ex : ey; out.depth_m = alongX ? ey : ex;
    }
    if (Array.isArray(place.bottom_center_m)) {
      if (dx) out.x = round(place.bottom_center_m[0] + dx);
      if (dy) out.y = round(place.bottom_center_m[1] + dy);
    } else {
      const facing = host.facing();
      if (!facing) return null;
      const [fx, fy] = facing, ahead = dx * fx + dy * fy, aside = -dx * fy + dy * fx;
      if (ahead) out.forward_m = round(place.forward_m + ahead);
      if (aside) out.left_m = round(place.left_m + aside);
    }
    return out;
  }
  function commit(id, from, to, resized) {
    const changes = values(id, from, to, resized);
    if (changes && Object.keys(changes).length) host.write(id, changes);
  }
  // 拖的當下只挪畫面（那一件的框與選取框），放開才寫回、等伺服器排好再整張重畫。
  function preview(state, box) {
    const group = svg.querySelector(`g[data-furniture="${CSS.escape(state.id)}"]`);
    if (state.mode === "move") {
      const a = screen(box.x0, box.y0), b = screen(state.box.x0, state.box.y0);
      group?.setAttribute("transform", `translate(${a[0] - b[0]} ${a[1] - b[1]})`);
    } else {
      const ring = [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]].map(p => screen(...p).join(","));
      group?.querySelector("polygon")?.setAttribute("points", ring.join(" "));
    }
    decorate(box);
  }
  // 轉 90 度：中心不動、寬深對調；轉完超出房間就整塊推回來。
  function turn(id) {
    const item = drawn(id);
    if (!item || !turnable(id)) return;
    const b = bounds(item.polygon), cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    const hx = (b.y1 - b.y0) / 2, hy = (b.x1 - b.x0) / 2;
    let next = {x0: cx - hx, x1: cx + hx, y0: cy - hy, y1: cy + hy};
    const push = (low, high, size) => low < 0 ? -low : high > size ? size - high : 0;
    const mx = push(next.x0, next.x1, plan.room.Lx), my = push(next.y0, next.y1, plan.room.Ly);
    next = {x0: next.x0 + mx, x1: next.x1 + mx, y0: next.y0 + my, y1: next.y1 + my};
    const changes = values(id, b, next, false) || {};
    changes.yaw_deg = (spec(id).placement.yaw_deg + 90) % 360;
    host.write(id, changes);
  }
  // 對中：整塊沿房間左右方向挪到兩支喇叭的中線（沒有兩支就是房間正中），前後不動。
  function centre(id = picked) {
    const item = id && drawn(id), line = host.centreLine();
    if (!item || !line) return;
    const b = bounds(item.polygon), shift = line.at - (line.axis === 0 ? (b.x0 + b.x1) / 2 : (b.y0 + b.y1) / 2);
    if (Math.abs(shift) < 1e-9) return;
    const [mx, my] = clampShift(b, line.axis === 0 ? shift : 0, line.axis === 1 ? shift : 0, plan.room);
    commit(id, b, {x0: b.x0 + mx, x1: b.x1 + mx, y0: b.y0 + my, y1: b.y1 + my}, false);
  }

  svg.addEventListener("plan-drawn", event => {
    if (event.target !== svg || event.detail.vertical || event.detail.zoomed) return;
    plan = event.detail.plan; unit = event.detail.unit || 1;
    // 換了一份方案、或那一件被拿掉：選取跟著清掉，右欄不留一組沒有東西的數字。
    if (picked && !(drawn(picked) && host.editable(picked))) { picked = null; host.selected(null); }
    decorate();
  });
  svg.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !plan || host.busy()) return;
    const handle = event.target.closest?.("[data-furniture-handle]");
    const group = event.target.closest?.("g[data-furniture]");
    if (handle && picked) {
      event.preventDefault();
      if (handle.dataset.furnitureHandle === "turn") { turn(picked); return; }
      drag = {id: picked, mode: handle.dataset.furnitureHandle};
    } else if (group && host.editable(group.dataset.furniture)) {
      select(group.dataset.furniture);
      drag = {id: picked, mode: "move"};
    } else {
      // 點到喇叭、座位那幾點交給 plan_drag.js；點空白處取消選取。
      if (!event.target.closest?.("g[data-keys]")) select(null);
      return;
    }
    const start = metres(event), item = drawn(drag.id);
    if (!start || !item) { drag = null; return; }
    Object.assign(drag, {from: start, box: bounds(item.polygon), pointer: event.pointerId, moved: false,
                         pixel: [event.clientX, event.clientY]});
    svg.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  svg.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    if (!drag.moved && Math.hypot(event.clientX - drag.pixel[0], event.clientY - drag.pixel[1]) < 3) return;
    const at = metres(event);
    if (!at) return;
    drag.moved = true;
    drag.next = nextBox(drag, at);
    preview(drag, drag.next);
  });
  const stop = event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const done = drag;
    drag = null;
    if (done.moved && done.next) commit(done.id, done.box, done.next, done.mode !== "move");
  };
  svg.addEventListener("pointerup", stop);
  svg.addEventListener("pointercancel", stop);
  // 鍵盤：選中後方向鍵一次挪 0.1 m，Esc 取消選取。
  svg.addEventListener("keydown", event => {
    if (!picked || !plan || host.busy()) return;
    if (event.key === "Escape") { select(null); return; }
    const step = {ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, STEP], ArrowDown: [0, -STEP]}[event.key];
    const item = drawn(picked);
    if (!step || !item) return;
    event.preventDefault();
    const b = bounds(item.polygon), [mx, my] = clampShift(b, step[0], step[1], plan.room);
    if (mx || my) commit(picked, b, {x0: b.x0 + mx, x1: b.x1 + mx, y0: b.y0 + my, y1: b.y1 + my}, false);
  });
  return {select, centre, turn, picked: () => picked};
}
window.furnitureEdit = {bind};

// ── 01 的接線：選中那一件時右欄只露它自己的數字；「＋ 家具」放一件到預設位置並選中它；對中、移除。 ──
window.addEventListener("DOMContentLoaded", () => {
  const svg = document.getElementById("plan-xy"), panel = document.getElementById("furniture-editor");
  if (!svg || !panel) return;
  const byId = (id) => document.getElementById(id);
  const entry = (id) => (inputPreview.furniture_items || []).find(item => item.furniture_id === id);
  const control = bind(svg, {
    item: (id) => (scheme.furniture || []).find(item => item.furniture_id === id),
    editable: (id) => Boolean(entry(id)?.editable),
    facing: () => inputPreview.facing || null,
    busy: () => inputBusy || document.querySelector("main").inert,
    centreLine() {
      const room = scheme.scene.room_m, [a, b] = Object.values(scheme.speakers || {});
      if (!a || !b || ![a.x, a.y, b.x, b.y].every(Number.isFinite))
        return {axis: room.Ly <= room.Lx ? 1 : 0, at: (room.Ly <= room.Lx ? room.Ly : room.Lx) / 2};
      const axis = Math.abs(a.y - b.y) >= Math.abs(a.x - b.x) ? 1 : 0, key = axis ? "y" : "x";
      return {axis, at: (a[key] + b[key]) / 2};
    },
    // 寫回那一件的數字格，照手打一樣發 input、change（自動檢查、自動存檔都走原本那一條）。
    write(id, changes) {
      const role = entry(id)?.role;
      if (!role) return;
      for (const [key, value] of Object.entries(changes)) {
        const input = byId(`furniture-${role}-${key}`);
        if (!input) continue;
        input.value = String(value);
        if (input.tagName === "INPUT") input.dataset.originalValue = JSON.stringify(value);
        input.dispatchEvent(new Event("input", {bubbles: true}));
        input.dispatchEvent(new Event("change", {bubbles: true}));
      }
    },
    selected: showPicked,
  });
  function showPicked(id) {
    const role = id ? entry(id)?.role : null;
    for (const area of panel.querySelectorAll(".furniture-fields")) area.classList.toggle("picked", area.id === `furniture-${role}-fields`);
    byId("furniture-picked").hidden = !role;
    byId("furniture-pick-hint").hidden = Boolean(role) || !(inputPreview.furniture_items || []).some(item => item.editable);
    const kind = (scheme.furniture || []).find(item => item.furniture_id === id)?.kind;
    if (role) byId("furniture-picked-name").textContent = lookUp(labels.furniture_kinds || {}, kind, "家具");
  }
  window.furniturePicked = () => control.picked();
  window.showFurniturePicked = () => showPicked(control.picked());
  const menu = byId("add-furniture-menu"), add = byId("add-furniture");
  const closeMenu = () => { menu.hidden = true; add.setAttribute("aria-expanded", "false"); };
  add.addEventListener("click", () => {
    const opening = menu.hidden;
    menu.hidden = !opening; add.setAttribute("aria-expanded", String(opening));
    if (opening) menu.querySelector("button:not([disabled])")?.focus();
  });
  document.addEventListener("pointerdown", event => { if (!menu.hidden && !event.target.closest("#add-furniture, #add-furniture-menu")) closeMenu(); });
  menu.addEventListener("keydown", event => { if (event.key === "Escape") { closeMenu(); add.focus(); } });
  menu.addEventListener("click", event => {
    const kind = event.target.closest("button[data-kind]")?.dataset.kind;
    if (!kind) return;
    closeMenu();
    // 放下去就換到平面圖、選中那一件，接著直接拖。
    action(async () => {
      if (!await editInput("furniture", kind)) return;
      byId("view-plan-xy")?.click();
      control.select(inputDefaults.furniture[kind].item.furniture_id);
    });
  });
  byId("furniture-centre").addEventListener("click", () => control.centre());
  byId("furniture-remove").addEventListener("click", () => {
    const role = entry(control.picked())?.role;
    if (!role) return;
    control.select(null);
    action(() => editInput("remove_furniture", role));
  });
});
})();
