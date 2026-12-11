/* 平面圖上直接擺家具（老闆 12-01 畫布留言）：在平面圖上點一件就選中，拖它是移動、拖四角是改大小、天雲旁邊的小圓點轉 90 度；
   一次走 0.1 m，不拖出房間。放開才把公尺數寫回那一件的數字格（跟手打同一條路：input、change → 自動檢查、存檔），
   圖、3D 都等伺服器排好的那一份再重畫；數字格只當備用。
   不綁頁面：window.furnitureEdit.bind(svg, host) 掛在任何畫了 data-furniture 家具的平面圖上（plan.js 畫完發 plan-drawn），
   host 給「能不能改、忙不忙、寫回」三件事；01 的接線在檔尾（02 之後拖書桌、沙發、茶几用同一支）。
   座標：格子一律寫房間座標 x、y（老闆 12-02）；跟著主位的家具（沙發、茶几、書桌）存檔時由 app.js 換回「主位前方、左方」，
   所以 02 移主位時照樣跟著人走。圖、存的那組數、面向都照畫這張圖的同一份回覆（plan_objects.py 的 placement、facing）。 */
(() => {
const STEP = 0.1, SMALLEST = 0.2, NS = "http://www.w3.org/2000/svg";
const CORNERS = {sw: [-1, 1], se: [1, 1], ne: [1, -1], nw: [-1, -1]};
const round = (value) => Math.round(value * 1e4) / 1e4;
const floor4 = (value) => Math.floor(value * 1e4 + 1e-6) / 1e4;
// 白線、底色照頁面那一套（深炭灰）；寫在 style 裡讓 var() 一定生效，沒有那幾個顏色變數的頁面退回定稿的色。
const LINE = "stroke:var(--ink,#e4e5e7)", FILL = "fill:var(--panel,#3a3c41)";
const snap = (value) => Math.round(value / STEP) * STEP;
const shift = (b, mx, my) => ({x0: b.x0 + mx, x1: b.x1 + mx, y0: b.y0 + my, y1: b.y1 + my});

function node(name, attrs) {
  const item = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
  return item;
}
function bounds(polygon) {
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1]);
  return {x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys)};
}
// 位移夾在房間外接長方形裡：本來就在裡面的不准出去；本來就出界的（壞方案）只准往裡挪，不硬拉。
function clampShift(box, dx, dy, room) {
  const fit = (d, low, high, size) => Math.min(Math.max(d, Math.min(0, -low)), Math.max(0, size - high));
  return [fit(dx, box.x0, box.x1, room.Lx), fit(dy, box.y0, box.y1, room.Ly)];
}
// 盒子四角都在房間裡：外接長方形之內，有切角（plan.outline，逆時針的凸多邊形）也要在每一面牆的裡面。
function fits(box, plan) {
  const tol = 1e-9, {Lx, Ly} = plan.room;
  if (box.x0 < -tol || box.y0 < -tol || box.x1 > Lx + tol || box.y1 > Ly + tol) return false;
  const ring = plan.outline;
  if (!ring?.length) return true;
  const corners = [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]];
  return ring.every((a, i) => {
    const b = ring[(i + 1) % ring.length];
    return corners.every(([x, y]) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -tol);
  });
}
function bind(svg, host) {
  let picked = null, drag = null, plan = null, unit = 1;
  // 畫面上那一件現在在哪：拖完、圖還沒重畫之前，伺服器那份 plan 還停在舊位置；使用者看到的是上一次放開留下的那一格。
  // 下一次拖要從看到的那一格起算（#1703：連拖兩次，第一次的存檔回覆晚到，第二次的移動才不會從舊圖重算而少掉）。
  // 圖重畫（plan-drawn）時兩張都清掉，交回伺服器那一份。
  const shown = new Map(), localPlacement = new Map();
  const screen = (x, y) => window.planMap.toScreen(svg, [x, y]);
  const roomDelta = delta => window.planMap.screenToRoomDelta(svg, delta);
  // 圖、存的位置、面向都照伺服器同一份回覆（plan.js 畫完發 plan-drawn）：那一件畫在哪、當時存的是哪一組數，一起換算。
  const drawn = (id) => (plan?.furniture || []).find(item => item.id === id);
  const placed = (id) => localPlacement.get(id) ?? drawn(id)?.placement;
  const visualBox = (id) => shown.get(id) ?? (drawn(id) ? bounds(drawn(id).polygon) : null);
  const roomPlaced = (id) => Array.isArray(placed(id)?.bottom_center_m);
  const tilted = (id) => Boolean(placed(id)?.tilt_deg);
  // 只有房間座標的家具能轉（天雲）；跟著主位的家具朝向跟著人，不另外轉。
  const turnable = (id) => roomPlaced(id) && !tilted(id);
  // 寬是沿 x 還是沿 y：天雲照它自己的角度（0、180 度寬沿 x），跟著主位的寬沿聆聽者左右（面向沿 x 時寬沿 y）。
  function widthAlongX(id) {
    if (roomPlaced(id)) return placed(id).yaw_deg % 180 === 0;
    return plan.facing ? plan.facing[0] === 0 : true;
  }
  // 往 (mx, my) 挪：碰到切角牆就一格一格（0.1 m）往回收，收到放得下為止；本來就放不下的（壞方案）照外接長方形夾。
  function settle(b, mx, my, shape = (x, y) => shift(b, x, y)) {
    const want = shape(mx, my);
    if (fits(want, plan) || !fits(b, plan)) return want;
    const steps = (d) => { const n = Math.floor(Math.abs(d) / STEP + 1e-9), out = [d]; for (let i = n; i >= 0; i--) out.push(Math.sign(d) * i * STEP); return out; };
    let best = shape(0, 0), score = -1;
    for (const x of steps(mx)) for (const y of steps(my)) {
      const box = shape(x, y), gain = Math.abs(x) + Math.abs(y);
      if (gain > score && fits(box, plan)) { best = box; score = gain; }
    }
    return best;
  }

  function select(id) {
    if (id && !host.editable(id)) id = null;
    if (id === picked) { if (id) window.showSetupTab?.("furniture"); return; }  // 點已選著的那一件：右欄在別頁時也換回「家具」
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
    const b = box || (picked && visualBox(picked));
    if (!item || !b) return;
    const pad = 3 * unit, layer = node("g", {class: "furniture-pick"});
    const [a, c] = [screen(b.x0, b.y0), screen(b.x1, b.y1)];
    const [left, top] = [Math.min(a[0], c[0]), Math.min(a[1], c[1])];
    const [right, bottom] = [Math.max(a[0], c[0]), Math.max(a[1], c[1])];
    layer.append(node("rect", {x: left - pad, y: top - pad, width: right - left + 2 * pad, height: bottom - top + 2 * pad,
      fill: "none", style: LINE, "stroke-width": 1.5 * unit, "pointer-events": "none"}));
    if (!tilted(picked)) for (const [name, [sx, sy]] of Object.entries(CORNERS)) {
      const x = sx < 0 ? left : right, y = sy < 0 ? top : bottom, size = 9 * unit;
      layer.append(node("rect", {x: x - size / 2, y: y - size / 2, width: size, height: size, "data-furniture-handle": name,
        style: `${LINE};${FILL};cursor:${sx * sy < 0 ? "nesw" : "nwse"}-resize`, "stroke-width": 1.5 * unit}));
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

  // 拖到這裡時的新外框（公尺）：移動整塊平移；拖角是那一角跟著走、對角不動，最小 0.2 m。都不出房間、不壓切角。
  function nextBox(state) {
    const room = plan.room, b = state.box;
    const [dx, dy] = state.delta.map(snap);
    if (state.mode === "move") {
      const [mx, my] = clampShift(b, dx, dy, room);
      return settle(b, mx, my);
    }
    const [sx, sy] = state.edges;
    return settle(b, dx, dy, (mx, my) => {
      const next = {...b};
      if (sx < 0) next.x0 = Math.min(Math.max(b.x0 + mx, Math.min(0, b.x0)), b.x1 - SMALLEST);
      else next.x1 = Math.max(Math.min(b.x1 + mx, Math.max(room.Lx, b.x1)), b.x0 + SMALLEST);
      if (sy < 0) next.y0 = Math.min(Math.max(b.y0 + my, Math.min(0, b.y0)), b.y1 - SMALLEST);
      else next.y1 = Math.max(Math.min(b.y1 + my, Math.max(room.Ly, b.y1)), b.y0 + SMALLEST);
      return next;
    });
  }
  // 新外框換回那一件要寫的值：位移照面向換成前方／左方（天雲直接是房間 x、y），尺寸照寬沿哪一軸換成寬、深。
  // 位置照畫這張圖時存的那一組數加位移（不是頁面上已經又改過的數），連按兩次、圖還沒回來也不會疊兩次。
  function values(id, from, to, resized) {
    const place = placed(id), cloud = roomPlaced(id), out = {};
    if (!place) return null;
    let ex = to.x1 - to.x0, ey = to.y1 - to.y0;
    if (resized) {
      ex = floor4(ex); ey = floor4(ey);
      const alongX = widthAlongX(id);
      out.width_m = alongX ? ex : ey; out.depth_m = alongX ? ey : ex;
    }
    // 位置一律寫房間座標 x、y（老闆 12-02）：天雲照它存的底面中心加位移，跟著主位那幾件照圖上那一件的中心加位移
    // （存檔時 app.js 換回前方、左方）。位移的起點是這一次拖的 from：畫面上看到的那一格（可能上一次拖完、圖還沒重畫），
    // 不是圖上過時的舊位置，連拖兩次才不會少掉第一次（#1703）。
    for (const axis of [0, 1]) {
      const [low, high, size] = axis ? [to.y0, to.y1, plan.room.Ly] : [to.x0, to.x1, plan.room.Lx];
      const before = (axis ? from.y0 + from.y1 : from.x0 + from.x1) / 2, d = (low + high) / 2 - before;
      if (Math.abs(d) < 1e-9) continue;
      const base = cloud ? place.bottom_center_m[axis] : before;
      let stored = round(base + d);
      // 捨到小數四位可能讓貼牆那一邊多出一點點：往裡收 0.0001。
      const centre = before + (stored - base), half = (axis ? ey : ex) / 2;
      if (centre + half > size + 1e-9 && high <= size + 1e-9) stored = round(stored - 1e-4);
      else if (centre - half < -1e-9 && low >= -1e-9) stored = round(stored + 1e-4);
      out[axis ? "y" : "x"] = stored;
    }
    // 圖上是 01 搜出來的那一間（room_search.js）：跟著主位那幾件照那一間的主位與面向畫，寫回的是表單那一間的座標，
    // 照「離主位前方、左方多遠」換回去，不然放開之後整件差了兩間主位的距離（Fable 審第 1 條）。天雲是房間座標，照舊。
    const toForm = cloud ? null : window.searchToForm?.();
    if (toForm && ("x" in out || "y" in out)) {
      const was = [(from.x0 + from.x1) / 2, (from.y0 + from.y1) / 2];
      const now = [out.x ?? was[0], out.y ?? was[1]];
      const [a, b] = [toForm(was), toForm(now)];
      delete out.x; delete out.y;
      // 兩間主位差的不是 0.0001 的整數倍時，捨到小數四位可能讓貼牆那一件在圖上那一間多出牆一點點（Fable 複查第 2 條）：
      // 捨完換回圖上那一間查一次，出牆就往裡收 0.0001（新外框本來就在牆裡才收）。
      const inside = (c) => [0, 1].every(i => {
        const half = (i ? ey : ex) / 2, size = i ? plan.room.Ly : plan.room.Lx, edge = i ? [to.y0, to.y1] : [to.x0, to.x1];
        return (c[i] - half >= -1e-9 || edge[0] < -1e-9) && (c[i] + half <= size + 1e-9 || edge[1] > size + 1e-9);
      });
      for (const axis of [0, 1]) {
        if (Math.abs(b[axis] - a[axis]) <= 1e-9) continue;
        const near = round(b[axis]), other = b[1 - axis];
        const pick = [near, round(near - 1e-4), round(near + 1e-4)].find(value =>
          inside(toForm.back(axis ? [other, value] : [value, other]))) ?? near;
        out[axis ? "y" : "x"] = pick;
        b[axis] = pick;
      }
    }
    return out;
  }
  // 寫回成功：下一次拖、下一次排版都從這一格起算，不等伺服器重畫（#1703）。
  function remember(id, changes, box) {
    shown.set(id, {...box});
    const place = placed(id);
    if (!place || !roomPlaced(id)) return;  // 跟著主位的家具存的是前方、左方，下一次拖用盒子換算就夠
    const next = {...place, bottom_center_m: [...place.bottom_center_m]};
    if ("x" in changes) next.bottom_center_m[0] = changes.x;
    if ("y" in changes) next.bottom_center_m[1] = changes.y;
    if ("yaw_deg" in changes) next.yaw_deg = changes.yaw_deg;
    localPlacement.set(id, next);
  }
  function commit(id, from, to, resized) {
    const changes = values(id, from, to, resized);
    if (changes && Object.keys(changes).length) {
      remember(id, changes, to);
      host.write(id, changes);
    } else {
      shown.set(id, {...to});
    }
  }
  // 拖的當下只挪畫面（那一件的框與選取框），放開才寫回、等伺服器排好再整張重畫。
  const shape = (id) => svg.querySelector(`g[data-furniture="${CSS.escape(id)}"]`);
  // 畫面上那一件從圖上的位置（drawn）搬到 box：圖重畫過、基準換了，也用同一個絕對盒子重畫，不會再套一次位移。
  function placeGroup(id, box) {
    const group = shape(id), item = drawn(id);
    if (!group) return;
    group.removeAttribute("transform");
    if (!item) return;
    const base = bounds(item.polygon);
    const a = screen(box.x0, box.y0), b = screen(base.x0, base.y0);
    if (Math.abs(a[0] - b[0]) > 1e-9 || Math.abs(a[1] - b[1]) > 1e-9)
      group.setAttribute("transform", `translate(${a[0] - b[0]} ${a[1] - b[1]})`);
  }
  function preview(state, box) {
    const group = shape(state.id);
    if (state.mode === "move") placeGroup(state.id, box);
    else {
      group?.removeAttribute("transform");
      const ring = [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]].map(p => screen(...p).join(","));
      group?.querySelector("polygon")?.setAttribute("points", ring.join(" "));
    }
    shown.set(state.id, {...box});
    decorate(box);
  }
  // 手勢被瀏覽器取消：不寫回，圖放回按下時那一格（可能是上一次拖完、還沒重畫的位置）。
  function restore(state) {
    const group = shape(state.id);
    if (state.mode === "move") placeGroup(state.id, state.box);
    else {
      group?.removeAttribute("transform");
      const ring = [[state.box.x0, state.box.y0], [state.box.x1, state.box.y0],
        [state.box.x1, state.box.y1], [state.box.x0, state.box.y1]].map(p => screen(...p).join(","));
      group?.querySelector("polygon")?.setAttribute("points", ring.join(" "));
    }
    shown.set(state.id, {...state.box});
    decorate();
  }
  // 轉 90 度：中心不動、寬深對調；轉完超出房間就整塊推回來，推回來還放不下（比房間寬、壓到切角）就不轉。
  function turn(id) {
    const item = drawn(id);
    const b = item && visualBox(id);
    if (!item || !b || !turnable(id)) return;
    const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    const hx = (b.y1 - b.y0) / 2, hy = (b.x1 - b.x0) / 2;
    let next = {x0: cx - hx, x1: cx + hx, y0: cy - hy, y1: cy + hy};
    const push = (low, high, size) => low < 0 ? -low : high > size ? size - high : 0;
    next = shift(next, push(next.x0, next.x1, plan.room.Lx), push(next.y0, next.y1, plan.room.Ly));
    if (!fits(next, plan)) return;
    const changes = values(id, b, next, false) || {};
    changes.yaw_deg = (placed(id).yaw_deg + 90) % 360;
    remember(id, changes, next);
    host.write(id, changes);
  }
  // 兩支喇叭的中線：沿聆聽者左右那一軸（面向沿 x 時是 y）取兩支喇叭的中點；定不出面向時看兩支喇叭哪一軸隔得遠；
  // 沒有兩支喇叭就是房間正中。
  function centreLine() {
    const room = plan.room, points = (plan.speakers || []).map(item => item.point);
    const axis = plan.facing ? (plan.facing[0] !== 0 ? 1 : 0)
      : points.length === 2 ? (Math.abs(points[0].y - points[1].y) >= Math.abs(points[0].x - points[1].x) ? 1 : 0)
      : (room.Ly <= room.Lx ? 1 : 0);
    const key = axis ? "y" : "x";
    return {axis, at: points.length === 2 ? (points[0][key] + points[1][key]) / 2 : (axis ? room.Ly : room.Lx) / 2};
  }
  // 對中：整塊沿房間左右方向挪到兩支喇叭的中線（沒有兩支就是房間正中），前後不動。
  function centre(id = picked) {
    const item = id && drawn(id), b = item && visualBox(id);
    if (!item || !b || host.busy()) return;
    const line = centreLine();
    const gap = line.at - (line.axis === 0 ? (b.x0 + b.x1) / 2 : (b.y0 + b.y1) / 2);
    if (Math.abs(gap) < 1e-9) return;
    const [mx, my] = clampShift(b, line.axis === 0 ? gap : 0, line.axis === 1 ? gap : 0, plan.room);
    commit(id, b, settle(b, mx, my), false);
  }

  svg.addEventListener("plan-drawn", event => {
    if (event.target !== svg || event.detail.vertical || event.detail.zoomed) return;
    const front = plan?.front_wall;
    plan = event.detail.plan; unit = event.detail.unit || 1;
    // 新的圖是伺服器排好的那一份：圖上畫哪就從哪裡起算，上一次拖完留下的本機位置收掉。
    // 晚到的舊回覆由 app.js 的序號與改動版次擋掉，不會走到這裡把新的位置蓋回去（#1703）。
    shown.clear(); localPlacement.clear();
    // 那一件被拿掉（或換了一份方案）選取才清掉；圖畫不出來時照樣留著，右欄那組數字還能補。
    if (picked && !host.editable(picked)) { picked = null; host.selected(null); }
    const current = drag && drawn(drag.id);
    // 重畫後那一件的位置變了也照主線的行為不取消拖曳；拖到一半的位移改用重畫後的基準重畫，畫面不跳。
    if (drag && (picked !== drag.id || !current || front !== plan.front_wall)) drag = null;
    // 重畫時接著顯示已拖到的位置，等放開才寫回。
    if (drag?.moved) {
      drag.next = nextBox(drag);
      preview(drag, drag.next);
    } else decorate();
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
      // 點空白處取消選取（點到喇叭、座位那幾點不算空白）。
      if (!event.target.closest?.("g[data-keys]")) select(null);
      return;
    }
    const item = drawn(drag.id);
    if (!item || !svg.dataset.map) { drag = null; return; }
    const edges = drag.mode === "move" ? null : roomDelta(CORNERS[drag.mode]);
    // 上一次拖完、圖還沒重畫的家具：從畫面上那一格起算（visualBox），不是從舊圖那一格。
    const box = visualBox(drag.id) ?? bounds(item.polygon);
    Object.assign(drag, {box, pointer: event.pointerId, moved: false,
                         pixel: [event.clientX, event.clientY], delta: [0, 0], edges});
    event.preventDefault();
  });
  // 移動、放開、取消收在整個視窗：按下後很快甩出圖外（還沒捕捉指標）也收得到放開，不會卡在拖到一半、
  // 之後空手移回圖上時家具黏著游標跑（逐塊審主線第二步 agy 第二輪 B06；門窗立面圖同一個修法）。
  window.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {
      // 放開那一下落在視窗外也收不到：滑鼠已經空手，當成手勢取消，不寫回。
      const done = drag;
      drag = null;
      if (done.moved) restore(done);
      return;
    }
    const dx = event.clientX - drag.pixel[0], dy = event.clientY - drag.pixel[1];
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    const matrix = svg.getScreenCTM();
    if (!matrix || !svg.dataset.map) return;
    // 只累加指標的位移。畫框重算或捲動畫面時，圖的原點可能移動，不跟著算進拖曳。
    const vector = new DOMPoint(dx, dy, 0, 0).matrixTransform(matrix.inverse());
    const [mx, my] = roomDelta([vector.x, vector.y]);
    drag.pixel = [event.clientX, event.clientY];
    drag.delta = [drag.delta[0] + mx, drag.delta[1] + my];
    // 真的拖了才抓住指標：只點一下不抓，click 照樣落在那一件上（圖下面那一行照舊寫它的說明）。
    if (!drag.moved) svg.setPointerCapture(event.pointerId);
    drag.moved = true;
    drag.next = nextBox(drag);
    preview(drag, drag.next);
  });
  window.addEventListener("pointerup", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const done = drag;
    drag = null;
    if (done.moved && done.next) commit(done.id, done.box, done.next, done.mode !== "move");
  });
  window.addEventListener("pointercancel", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const done = drag;
    drag = null;
    if (done.moved) restore(done);
  });
  // 鍵盤：選中後方向鍵一次挪 0.1 m，Esc 取消選取。
  svg.addEventListener("keydown", event => {
    if (!picked || !plan || host.busy()) return;
    if (event.key === "Escape") { select(null); return; }
    const step = {ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, -STEP], ArrowDown: [0, STEP]}[event.key];
    const item = drawn(picked);
    if (!step || !item) return;
    event.preventDefault();
    const {scale} = JSON.parse(svg.dataset.map);
    const [dx, dy] = roomDelta(step.map(value => value * scale));
    const b = visualBox(picked) ?? bounds(item.polygon);
    const [mx, my] = clampShift(b, dx, dy, plan.room), next = shift(b, mx, my);
    if ((mx || my) && (fits(next, plan) || !fits(b, plan))) commit(picked, b, next, false);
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
    editable: (id) => Boolean(entry(id)?.editable),
    busy: () => inputBusy || document.querySelector("main").inert,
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
    // 圖上點了一件：右欄換到「家具」那一頁，底下露它的數字（老闆 12-05：點圖上的東西右邊就到那一項）。
    selected(id) { showPicked(id); if (id) window.showSetupTab?.("furniture"); },
  });
  // 右欄上面一排是已經擺了的家具（圖畫不出來時也點得到，數字格才補得回來），選中那一件按下去的樣子，底下只露它的數字。
  function showPicked(id) {
    const role = id ? entry(id)?.role : null, editable = (inputPreview.furniture_items || []).filter(item => item.editable);
    for (const area of panel.querySelectorAll(".furniture-fields")) area.classList.toggle("picked", area.id === `furniture-${role}-fields`);
    byId("furniture-picked").hidden = !role;
    byId("furniture-pick-hint").hidden = Boolean(role) || !editable.length;
    const list = byId("furniture-list");
    list.replaceChildren(...editable.map(item => {
      const kind = (scheme.furniture || []).find(spec => spec.furniture_id === item.furniture_id)?.kind;
      const button = document.createElement("button");
      Object.assign(button, {type: "button", className: "mini", textContent: lookUp(labels.furniture_kinds || {}, kind, "家具")});
      button.dataset.furnitureId = item.furniture_id;
      button.setAttribute("aria-pressed", String(item.furniture_id === id));
      return button;
    }));
    list.hidden = !editable.length;
  }
  byId("furniture-list").addEventListener("click", event => {
    const id = event.target.closest("button[data-furniture-id]")?.dataset.furnitureId;
    if (id) control.select(id === control.picked() ? null : id);
  });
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
