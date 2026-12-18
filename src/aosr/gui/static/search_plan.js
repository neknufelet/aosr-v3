// 02 喇叭和座位的平面（#1342 定稿）：照表單現在填的畫出程式能動的範圍；白方塊可以拖（設計稿 IA02），拖的就是表單那幾格。
// 喇叭框四邊各一個（離前牆最近／最遠、間距最窄／最寬），主位粗線兩端（喇叭到主位最近／最遠），禁區整塊拖、拉角改大小、× 刪掉。
// 範圍的數字只寫在右欄那幾格（圖上不再寫一次）；現在的兩支喇叭與主位畫實心小方塊。
// 左喇叭一個框（離前牆最近～最遠 × 半個間距最窄～最寬），右喇叭是它的鏡像；主位是中線上一段（喇叭離前牆＋喇叭到主位）；
// 座位不能搬時畫原方案的主位一點；禁區斜線、喇叭可用區虛線。房間、主位讀方案事實（search_start.js 的 facts）。
// 跟 01 平面圖一樣，前牆朝上。搜房型時畫最大的那一間（虛線是最小的那一間），兩間對齊前牆與中軸：
// 喇叭與主位是從前牆、中軸量的，房間大小變了它們跟著前牆走。
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const SEAT = 0.4;  // 主位畫成多大的椅子（公尺，只是示意）
function node(tag, attrs, text) {
  const item = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
  if (text !== undefined) item.textContent = text;
  return item;
}
function number(id) {
  const box = byId(id);
  if (!box || box.value.trim() === "") return null;
  const value = Number(box.value);
  return Number.isFinite(value) ? value : null;
}
// 兩格都是數字、前小後大（positive：還要大於 0，引擎的三個距離都是）才畫。
function span(low, high, positive = false) {
  const a = number(low), b = number(high);
  return a !== null && b !== null && a < b && (!positive || a > 0) ? [a, b] : null;
}
// 搜房型那一邊：有填範圍就用它，沒填就是方案的尺寸（固定）。
function rooms(facts) {
  const base = facts.room_m;
  if (document.querySelector("input[name=stage]:checked")?.value !== "one") return {room: base, small: null};
  const pick = (axis, key, end) => span(`room-${axis}-low`, `room-${axis}-high`, true)?.[end] ?? base[key];
  const room = {Lx: pick("x", "Lx", 1), Ly: pick("y", "Ly", 1), Lz: base.Lz};
  const small = {Lx: pick("x", "Lx", 0), Ly: pick("y", "Ly", 0)};
  return {room, small: small.Lx < room.Lx || small.Ly < room.Ly ? small : null};
}
// 前牆座標（d 離前牆、a 沿牆離中軸）換成房間的 x、y。
function frame(room, wall, offset) {
  const along = wall[0] === "x" ? room.Ly : room.Lx, axis = along / 2 + offset;
  return {
    x0: (d, a) => [d, axis + a], xL: (d, a) => [room.Lx - d, axis + a],
    y0: (d, a) => [axis + a, d], yL: (d, a) => [axis + a, room.Ly - d],
  }[wall];
}
// 平面圖頂端到頁底那一條之間放得下多高的房間（像素）：照頁面捲到最上面時量，不跟著人捲。
function fitHeight(svg, padY) {
  const rect = svg.getBoundingClientRect();
  if (!rect.width || !window.innerHeight) return Infinity;
  const top = rect.top + window.scrollY, foot = byId("ss-go")?.offsetHeight ?? 0, size = byId("ss-size")?.offsetHeight ?? 0;
  return Math.max(160, window.innerHeight - top - foot - size - 8 - 2 * padY);
}
function draw() {
  const svg = byId("ss-plan"), planMap = window.planMap;
  if (!svg || !planMap) return;
  svg.replaceChildren();
  const facts = typeof window.searchFacts === "function" ? window.searchFacts() : null;
  // 窄欄時左右各 64 px 的牆名留白放不下：左右兩個牆名不畫（上下兩個照畫），留白照主線的 36 px。
  // 房間不准壓得比主線還小：主線在 112 px 以上都畫得出房間與把手，這裡不准比主線更早清空，也不准把房間擠到
  // 把手互相疊住（窄圖上「離前牆最近」的把手中心會被「間距最寬」蓋住，拖了改到別格）。
  const width = svg.clientWidth, narrow = width < 2 * planMap.labelsPad + 40;
  const padX = narrow ? 36 : planMap.labelsPad, padY = 36;
  if (!facts || width < 2 * 36 + 40) {
    view = null;
    byId("plan-note").textContent = facts ? "" : "先讀一份方案";
    return;
  }
  const {room, small} = rooms(facts), wall = byId("front-wall").value || facts.front_wall_guess;
  const offset = number("axis-offset") ?? 0, at = frame(room, wall, offset);
  const basis = planMap.frame(wall, {u: [0, room.Lx], v: [0, room.Ly]});
  // 房間轉向時，高度上限隨畫面深度調整；房間框最多 840 像素，留空間給上下留白和頁面控制列。
  // 上限照畫面的兩個軸算（房間框最多 840 像素高，520 是短邊那一軸的基準）：同樣的前牆寬與進深，
  // 換一面牆當前牆、座標軸對調，縮尺也一樣。
  const heightLimit = Math.min(840, 520 * basis.height / Math.min(basis.width, basis.height));
  // 縮尺不小於主線那一套（主線拿房間原座標的 Lx 當畫面寬、Ly 當畫面高），但房間仍以放得進畫面為準：
  // 轉向後若比主線畫的小，就照主線的大小畫；主線的大小放不進畫面時（房間轉了九十度、寬的那一邊朝橫的）才照放得下的畫。
  const fits = (width - 2 * padX) / basis.width;
  let scale = Math.max(Math.min(fits, heightLimit / basis.height),
    Math.min(Math.min((width - 2 * 36) / room.Lx, 520 / room.Ly), fits));
  // 調擺位第一眼（#2009 P1）：捲動 0 時整個房間、主位與兩支喇叭都在畫面裡，頁底那一條不蓋到；只會縮小、不會放大。
  // 人按「放大」就照原本的大小畫（拖曳照樣能用，座標照 getScreenCTM 換算），「看全圖」一下回來。
  const fit = fitHeight(svg, padY), zoom = byId("plan-zoom");
  if (zoom) zoom.hidden = !(fit < basis.height * scale - 1);
  if (fit < basis.height * scale && zoom?.getAttribute("aria-pressed") !== "true") scale = fit / basis.height;
  const roomBox = {x: (width - basis.width * scale) / 2, y: padY, width: basis.width * scale, height: basis.height * scale};
  const height = roomBox.height + 2 * padY;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.style.height = `${height}px`;
  svg.dataset.map = JSON.stringify({...basis, scale, left: roomBox.x, top: roomBox.y});
  const px = point => planMap.toScreen(svg, point);
  const deepOf = wall[0] === "x" ? room.Lx : room.Ly, wideOf = wall[0] === "x" ? room.Ly : room.Lx;
  view = {room, wall, offset, deep: deepOf, wide: wideOf, low: window.searchMinDistance?.() ?? 0.05};
  const handle = (point, kind, extra = {}) => {
    const [x, y] = px(point);
    svg.append(node("rect", {x: x - 5, y: y - 5, width: 10, height: 10, class: "handle", "data-drag": kind, ...extra}));
  };
  const box = (corners, attrs) => svg.append(node("polygon", {points: corners.map(px).map(p => p.join(",")).join(" "), ...attrs}));
  // 靠右邊的字往左對齊（不跑出圖外）。
  const text = (point, words, attrs = {}) => {
    const [x, y] = px(point), anchor = x > width * 0.72 ? {"text-anchor": "end"} : {};
    svg.append(node("text", {x, y, ...attrs, ...anchor}, words));
  };
  const pattern = node("pattern", {id: "hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(node("line", {x1: 0, y1: 0, x2: 0, y2: 7, stroke: "currentColor", "stroke-width": 1.2}));
  const defs = node("defs", {});
  defs.append(pattern);
  // 非長方形房間（方案有平面：切角、推牆）照地板的角畫外框；搜房型時房間大小變了、那張平面對不上，照外框畫長方形（主線審查第一步第 34 條）。
  const outline = facts.plan_m && room.Lx === facts.room_m.Lx && room.Ly === facts.room_m.Ly ? facts.plan_m : null;
  svg.append(defs);
  if (outline) box(outline, {class: "room"});
  else svg.append(node("rect", {...roomBox, class: "room"}));
  planMap.wallLabels(svg, wall, roomBox, 1, null, !narrow);
  // 前牆那一邊加粗、寫字；中軸一條點劃線。
  const deep = wall[0] === "x" ? room.Lx : room.Ly, along = wall[0] === "x" ? room.Ly : room.Lx;
  const half = along / 2;
  if (small) {
    // 最小的那一間：對齊前牆、中軸（離中軸的偏移照同一格），畫虛線。
    const sDeep = wall[0] === "x" ? small.Lx : small.Ly, sHalf = (wall[0] === "x" ? small.Ly : small.Lx) / 2;
    box([at(0, -sHalf - offset), at(sDeep, -sHalf - offset), at(sDeep, sHalf - offset), at(0, sHalf - offset)], {class: "room-small"});
  }
  const [f1, f2] = [at(0, -half - offset), at(0, half - offset)];
  svg.append(node("line", {x1: px(f1)[0], y1: px(f1)[1], x2: px(f2)[0], y2: px(f2)[1], class: "front"}));
  const [m1, m2] = [at(0, 0), at(deep, 0)];
  svg.append(node("line", {x1: px(m1)[0], y1: px(m1)[1], x2: px(m2)[0], y2: px(m2)[1], class: "axis"}));
  const front = span("front-low", "front-high", true), spacing = span("spacing-low", "spacing-high", true);
  if (front && spacing) {
    // 面向前牆時的左手邊（同 wall_words.py 的 LEFT_OF）：x0 往 −y、xL 往 +y、y0 往 +x、yL 往 −x。
    const left = {x0: -1, xL: 1, y0: 1, yL: -1}[wall];
    for (const [side, name] of [[left, "左"], [-left, "右"]]) {
      const [s1, s2] = [side * spacing[0] / 2, side * spacing[1] / 2];
      box([at(front[0], s1), at(front[1], s1), at(front[1], s2), at(front[0], s2)], {class: side === left ? "range" : "range mirror"});
    }
    // 兩支各一個框、各一組把手（老闆 12-01）：拖哪一支的框，另一支照鏡像一起變（底下的值本來就只有離前牆與間距）。
    const mid = (front[0] + front[1]) / 2;
    for (const side of [left, -left]) {
      const [s1, s2] = [side * spacing[0] / 2, side * spacing[1] / 2];
      handle(at(front[0], (s1 + s2) / 2), "front-low");
      handle(at(front[1], (s1 + s2) / 2), "front-high");
      handle(at(mid, s1), "spacing-low");
      handle(at(mid, s2), "spacing-high");
    }
  }
  const locked = byId("seat-locked").checked, listen = span("listen-low", "listen-high", true);
  // 座位離後牆至少（#1414）：座位範圍收到界線為止；只有自訂模式畫出界線。
  const {value: rear, custom} = window.searchSeatRear();
  const seatAcross = locked ? facts.primary_m[wall[0] === "x" ? 1 : 0] : (window.seatRear?.centre(room, wall, outline) ?? along / 2) + offset;
  const behind = rear ? window.seatRear.wallBehind(room, wall, outline, seatAcross) : deep;
  view.seatLimit = rear ? Math.max(0, behind - rear) : deep;
  if (custom && rear && behind > rear) {
    const aside = seatAcross - (along / 2 + offset);
    window.seatRear.drawLimits(svg, [px(at(view.seatLimit, aside))]);
  }
  if (locked) {
    const [x, y] = px(facts.primary_m);
    svg.append(node("circle", {cx: x, cy: y, r: 5, class: "seat"}));
    text(facts.primary_m, "主位（不搬）", {class: "word", dx: 9, dy: -8});
  }
  // 現在的兩支喇叭（箱體寬 × 深，沒設箱體畫 0.25 m 見方）與主位（0.4 m 見方的椅子）：照右欄「現在」那幾格畫（打字、拖都即時跟著），
  // 沿前牆以方案裡兩支的中點為準；拖得動（拖完存回方案）。第一支是左聲道（方案事實照左、右排）。房型搜尋時房間會變，不畫。
  // 三條尺寸線（離前牆、間距、離喇叭）跟著畫，數字就寫在線旁邊（老闆 12-01「沒有喇叭距離前牆」）。
  view.now = null;
  const nowF = number("now-front"), nowS = number("now-spacing"), nowL = number("now-listen");
  if (!small && facts.speakers_m?.length === 2 && nowF > 0 && nowS > 0) {
    const along = wall[0] === "x" ? 0 : 1, across = 1 - along, inward = wall[1] === "0" ? 1 : -1;
    const plane = inward > 0 ? 0 : (along === 0 ? room.Lx : room.Ly);
    const mid = (facts.speakers_m[0][across] + facts.speakers_m[1][across]) / 2, left = {x0: -1, xL: 1, y0: 1, yL: -1}[wall];
    const point = (d, a) => (along === 0 ? [plane + inward * d, mid + a] : [mid + a, plane + inward * d]);
    // 座位離前牆 s 公尺時主位在哪（三維；座位不能搬就是方案那一點），周圍點照這個畫。現在那一點照方案主位的橫向位置；
    // 搜尋範圍的兩端照搜尋真的放座位的那一條線（前牆正中＋中軸偏移，同 search/layout.py 的 place；逐塊審主線第一步 #6）。
    const seatAt = (s, searched = false) => (locked ? facts.primary_m
      : [...(searched ? at(s, 0) : point(s, facts.primary_m[across] - mid)), number("ear-height") ?? facts.primary_m[2]]);
    // 最遠那一端：有「離後牆至少」就到界線為止（再後面的搜尋不收，周圍點也不用核）。
    const nearest = front && listen ? front[0] + listen[0] : 0, farthest = front && listen ? front[1] + listen[1] : 0;
    const reach = rear ? Math.max(nearest, Math.min(farthest, view.seatLimit)) : farthest;
    const ends = !locked && nowL > 0 ? [nowF + nowL, ...(front && listen ? [nearest, reach] : [])] : locked ? [0] : [];
    view.now = {mid, across, seatAt: ends.length ? {at: seatAt, ends} : null};
    const cab = facts.cabinet_m, d = (cab?.depth_m ?? 0.25) / 2, w = (cab?.width_m ?? 0.25) / 2;
    const square = ([x, y], a, b, attrs) => box([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]], attrs);
    // 座位的範圍：從現在的喇叭往後「離喇叭最近～最遠」，一張椅子寬的淡框；兩端各一個把手（跟喇叭框的把手不在同一處）。
    // 橫向畫在搜尋放座位的那一條線（前牆正中＋中軸偏移），不是方案主位現在的橫向位置（逐塊審主線第一步 #6）。
    if (!locked && listen) {
      const end = (value) => Math.min(nowF + value, view.seatLimit);
      const [n1, n2] = [end(listen[0]), end(listen[1])];
      box([at(n1, -SEAT / 2), at(n2, -SEAT / 2), at(n2, SEAT / 2), at(n1, SEAT / 2)], {class: "range seat-range"});
      handle(at(n1, 0), "listen-low");
      handle(at(n2, 0), "listen-high");
    }
    const dim = (from, to, words, shift) => {
      const [a, b] = [px(from), px(to)];
      svg.append(node("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "dim-line"}));
      for (const [x, y] of [a, b]) {
        const vertical = Math.abs(a[0] - b[0]) < 1;
        svg.append(node("line", vertical ? {x1: x - 4, y1: y, x2: x + 4, y2: y, class: "dim-line"} : {x1: x, y1: y - 4, x2: x, y2: y + 4, class: "dim-line"}));
      }
      svg.append(node("text", {x: (a[0] + b[0]) / 2 + shift[0], y: (a[1] + b[1]) / 2 + shift[1], class: "dim", "text-anchor": "middle"}, words));
    };
    // 離前牆那一條畫在左喇叭外側、範圍框再外面一點；間距那一條畫在喇叭前面（靠前牆那一側）。
    const outer = left * (Math.max(nowS / 2 + w, (spacing?.[1] ?? 0) / 2) + 0.25), gap = Math.max(nowF - d - 0.15, nowF / 2);
    const metres = (value) => `${exact(value)} m`;
    dim(point(0, outer), point(nowF, outer), metres(nowF), [-18, 4]);
    dim(point(gap, left * nowS / 2), point(gap, -left * nowS / 2), metres(nowS), [0, -6]);
    // 箱子轉向主位（產品預設指向每一組都朝主位對準，同 room3d.js 的喇叭）：深度那一邊順著喇叭到主位的連線。
    const seatNow = point(nowF + (nowL > 0 ? nowL : 1), facts.primary_m[across] - mid);
    const turned = ([x, y], half) => {
      const angle = Math.atan2(seatNow[1] - y, seatNow[0] - x), [c, s] = [Math.cos(angle), Math.sin(angle)];
      const corner = (u, v) => [x + u * c - v * s, y + u * s + v * c];
      return [corner(-half.d, -half.w), corner(half.d, -half.w), corner(half.d, half.w), corner(-half.d, half.w)];
    };
    // 兩支各照自己離前牆多深畫（不對稱的兩支不畫成平均深度）；「離前牆」那一格改了，兩支一起平移同一段
    // （同 search_cloud.js 的 moveLayout 存回方案的搬法；主線審查第一步第 44 條）。畫在中線哪一側照那一支真的在哪一側
    // （選對面牆、或左右聲道對調時，牆的左手邊不是它那一側；兩支沿牆同一點才照左手邊，同 moveLayout；包二複查 L1）。
    const own = facts.speakers_m.map((speaker) => (speaker[along] - plane) * inward), shift = nowF - (own[0] + own[1]) / 2;
    // 兩支離前牆比平均淺多少、深多少：拖「現在的喇叭」時每一支各自夾在最近距離與後牆之間（包二複查 L2）。
    view.now.spread = [Math.min(...own) - (own[0] + own[1]) / 2, Math.max(...own) - (own[0] + own[1]) / 2];
    const sides = facts.speakers_m.map((speaker, index) => Math.sign(speaker[across] - mid) || (index === 0 ? left : -left));
    [[sides[0], "左", own[0]], [sides[1], "右", own[1]]].forEach(([side, name, depth]) => {
      const at2 = point(depth + shift, side * nowS / 2), corners = turned(at2, {d, w});
      box(corners, {class: "now", "data-drag": "now-speaker"});
      // 左、右兩個字寫在箱子外側（離中軸那一邊、畫面座標），不壓在箱子上；外側擠到圖邊就寫在箱子下面（#2009 P1）。
      const shown = corners.map(px), xs = shown.map(([x]) => x), ys = shown.map(([, y]) => y), [cx] = px(at2), [ax] = px(at(0, 0));
      const outward = cx < ax ? -1 : 1, tx = outward < 0 ? Math.min(...xs) - 5 : Math.max(...xs) + 5, ty = (Math.min(...ys) + Math.max(...ys)) / 2 + 4;
      const fitsSide = outward < 0 ? tx - 14 >= 2 : tx + 14 <= width - 2;
      svg.append(node("text", fitsSide ? {x: tx, y: ty, class: "word speaker-word", "text-anchor": outward < 0 ? "end" : "start", "pointer-events": "none"}
        : {x: cx, y: Math.max(...ys) + 14, class: "word speaker-word", "text-anchor": "middle", "pointer-events": "none"}, name));
    });
    if (!locked && nowL > 0) {
      const seatA = facts.primary_m[across] - mid, seat = point(nowF + nowL, seatA);
      dim(point(nowF, seatA + SEAT), point(nowF + nowL, seatA + SEAT), metres(nowL), [-left * 18, 4]);
      square(seat, SEAT / 2, SEAT / 2, {class: "now", "data-drag": "now-seat"});
      // 「主位」兩個字畫在方塊正下方（畫面座標），不壓在方塊上；再設 pointer-events: none，
      // 字不管量起來多大都不會把按在方塊上的那一點接走（按下時要找的是有 data-drag 的方塊）。
      const [sx, sy] = px(seat), half = SEAT / 2 * JSON.parse(svg.dataset.map).scale;
      svg.append(node("text", {x: sx, y: sy + half + 14, class: "word", "text-anchor": "middle", "pointer-events": "none"}, "主位"));
    }
  }
  drawAround(svg, px, room, view.now ? view.now.seatAt : null, outline);
  // 搜擺位結果點了一組：那一組的兩支喇叭（小方塊）與主位（圓）畫實線。
  const placed = window.searchChosenPlacement?.();
  if (placed) {
    for (const point of Object.values(placed.speakers)) {
      const [x, y] = px([point.x, point.y]);
      svg.append(node("rect", {x: x - 7, y: y - 7, width: 14, height: 14, class: "placed"}));
    }
    if (placed.primary_m) {
      const [x, y] = px(placed.primary_m);
      svg.append(node("circle", {cx: x, cy: y, r: 7, class: "placed"}));
    }
  }
  // 天雲（投影）：中心在兩喇叭中點與主位的正中間（搜尋每一組照自己的重算），這裡取範圍的中間；深邊順面向軸。
  const cloud = window.searchCloud?.();
  if (cloud && front) {
    const speakers = (front[0] + front[1]) / 2;
    const seat = locked ? {x0: facts.primary_m[0], xL: room.Lx - facts.primary_m[0], y0: facts.primary_m[1], yL: room.Ly - facts.primary_m[1]}[wall]
      : listen ? (front[0] + listen[0] + front[1] + listen[1]) / 2 : null;
    if (seat !== null) {
      const centre = (speakers + seat) / 2, d = cloud.depth_m / 2, w = cloud.width_m / 2;
      box([at(centre - d, -w), at(centre + d, -w), at(centre + d, w), at(centre - d, w)], {class: "cloud"});
      text(at(centre + d, -w), "天雲（投影）", {class: "dim", dy: 16, "text-anchor": "end"});
    }
  }
  for (const [list, kind] of [["keep-out", "keep-out"], ["speaker-areas", "area"]]) {
    for (const [index, row] of [...(byId(list)?.querySelectorAll(".box-row") ?? [])].entries()) {
      const values = [...row.querySelectorAll("input")].map(input => input.value.trim() === "" ? NaN : Number(input.value));
      // 六格都填好、每一對前小後大才畫：檢查會拒收的不先畫成一塊。
      if (values.length < 6 || values.some(value => !Number.isFinite(value)) || !(values[0] < values[1] && values[2] < values[3] && values[4] < values[5])) continue;
      const [x1, x2, y1, y2] = values;
      box([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], kind === "keep-out" ? {class: kind, "data-drag": "keep-out", "data-row": index} : {class: kind});
      if (kind === "keep-out") {
        text([x1, y2], "禁區", {class: "dim", dy: -6});
        handle([x2, y2], "keep-out-size", {"data-row": index});
        const [cx, cy] = px([x1, y2]);
        svg.append(node("text", {x: cx + 5, y: cy + 16, class: "remove", "data-drag": "remove", "data-row": index}, "×"));
      }
    }
  }
  byId("plan-note").textContent = front && spacing ? "" : "填了離前牆與間距就畫出能動的範圍";
}
// 周圍座位（主位旁邊那幾點）跟著主位畫小點；現在、或座位搬到搜尋範圍兩端時會出房間的標紅，右欄一行講是哪幾點（老闆 12-01）。
// 有地板輪廓（逆時針的角）時水平照輪廓判：每一面牆都在左手邊才算房內，同搜尋判座位越界那一條（第 34 條）。
const DIRECTION = {left: "左", right: "右", front: "前", back: "後", up: "上", down: "下"};
const COUNT = ["", "一", "兩", "三", "四", "五", "六", "七", "八", "九"];
function drawAround(svg, px, room, seat, outline) {
  const facts = window.searchFacts?.(), out = [];
  const onFloor = (x, y) => (outline
    ? outline.every(([x0, y0], index) => {
      const [x1, y1] = outline[(index + 1) % outline.length];
      return (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) >= 0;
    })
    : x >= 0 && x <= room.Lx && y >= 0 && y <= room.Ly);
  const inside = ([x, y, z]) => onFloor(x, y) && z >= 0 && z <= room.Lz;
  for (const item of seat ? facts?.surrounding_m ?? [] : []) {
    // 第一個是現在那一點，其餘是搜尋範圍的兩端（照搜尋放座位的那一條線）。
    const near = (s, index) => seat.at(s, index > 0).map((value, axis) => value + item.offset_m[axis]);
    const leaves = seat.ends.some((s, index) => !inside(near(s, index)));
    if (leaves) out.push(DIRECTION[item.direction] ?? item.direction);
    const [x, y] = px(near(seat.ends[0], 0));
    svg.append(node("circle", {cx: x, cy: y, r: 3, class: leaves ? "around out" : "around"}));
  }
  const line = byId("around-message");
  if (line) line.textContent = out.length ? `${out.join("、")}那${COUNT[out.length] ?? out.length}點會跑出房間` : "";
}
// ---- 拖 ----
const STEP = 0.1;  // 拖的時候 0.1 m 一格（老闆 12-01）
let view = null;   // 上一次畫的換算：公尺 ↔ 畫面
let drag = null;
const snap = (value) => Math.round(value / STEP) * STEP;
const round = (value) => String(Number(snap(value).toFixed(2)));
const exact = (value) => String(Number(value.toFixed(2)));  // 尺寸線照格子裡的數字寫，不再對齊
function setField(id, value) {
  const input = byId(id);
  if (!input || input.value === exact(value)) return;
  input.value = exact(value);
  input.dispatchEvent(new Event("input", {bubbles: true}));
}
// 指標在房間裡的哪一點：{x, y} 房間座標，{d, a} 離前牆、沿牆離中軸。
function where(event) {
  if (!view) return null;
  const svg = byId("ss-plan"), matrix = svg.getScreenCTM();
  if (!matrix) return null;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  const [x, y] = window.planMap.toRoom(svg, [point.x, point.y]);
  const {room, wall, offset} = view, axis = (wall[0] === "x" ? room.Ly : room.Lx) / 2 + offset;
  const d = {x0: x, xL: room.Lx - x, y0: y, yL: room.Ly - y}[wall], a = (wall[0] === "x" ? y : x) - axis;
  return {x, y, d, a};
}
function moveTo(raw) {
  // 指標先對齊 0.1 m 再夾在範圍裡（先夾再對齊會被對齊推出界，例如最近距離 0.05 對齊成 0）。
  const at = {x: snap(raw.x), y: snap(raw.y), d: snap(raw.d), a: snap(raw.a)};
  const {kind} = drag, min = view.low, deep = view.deep, wide = view.wide;
  const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
  const gap = STEP;
  if (kind === "front-low") setField("front-low", clamp(at.d, min, number("front-high") - gap));
  else if (kind === "front-high") setField("front-high", clamp(at.d, number("front-low") + gap, deep));
  else if (kind === "spacing-low") setField("spacing-low", clamp(snap(2 * Math.abs(raw.a)), min, number("spacing-high") - gap));
  else if (kind === "spacing-high") setField("spacing-high", clamp(snap(2 * Math.abs(raw.a)), number("spacing-low") + gap, wide));
  // 座位範圍從現在的喇叭量起（畫的時候也是）：拖哪一端就是那一端離喇叭多遠，往前往後都拖得動。
  else if (kind === "listen-low") setField("listen-low", clamp(at.d - (number("now-front") ?? 0), min, number("listen-high") - gap));
  else if (kind === "listen-high") setField("listen-high", clamp(at.d - (number("now-front") ?? 0), number("listen-low") + gap, Math.max(number("listen-low") + gap, view.seatLimit - (number("now-front") ?? 0))));
  else if (kind === "now-speaker" && view.now && drag.start) {
    // 照按下之後指標移了多少搬（按下時存的 drag.from 與那時兩格的值），不照指標停在哪一點：不對稱的兩支各畫在自己的深度、
    // 抓在箱子邊上，按一下都不准跳（第 44 條）。對齊後沒移的那一軸照按下時的值放回，不經過夾（本來出界的不被偷改）。
    // 離前牆夾的是每一支自己的深度（較淺那支不准拖穿前牆、較深那支不准穿後牆），不是兩支的平均（包二複查 L2）。
    const {front, spacing, side, spread} = drag.start, lateral = (point) => (view.now.across === 0 ? point.x : point.y);
    const deeper = snap(raw.d - drag.from.d), wider = snap(2 * side * (lateral(raw) - lateral(drag.from)));
    setField("now-front", deeper ? clamp(front + deeper, min - spread[0], deep - spread[1]) : front);
    setField("now-spacing", wider ? clamp(spacing + wider, min, wide) : spacing);
  } else if (kind === "now-seat" && view.now) setField("now-listen", clamp(at.d - (number("now-front") ?? 0), min, deep));
  else if (kind === "keep-out" || kind === "keep-out-size") {
    const inputs = [...drag.row.querySelectorAll("input")];
    const put = (index, value) => { if (inputs[index].value !== round(value)) { inputs[index].value = round(value); } };
    if (kind === "keep-out") {
      const w = drag.box[1] - drag.box[0], h = drag.box[3] - drag.box[2];
      const x0 = clamp(drag.box[0] + at.x - drag.from.x, 0, view.room.Lx - w), y0 = clamp(drag.box[2] + at.y - drag.from.y, 0, view.room.Ly - h);
      put(0, x0); put(1, x0 + w); put(2, y0); put(3, y0 + h);
    } else {
      put(1, clamp(at.x, drag.box[0] + gap, view.room.Lx)); put(3, clamp(at.y, drag.box[2] + gap, view.room.Ly));
    }
    inputs[0].dispatchEvent(new Event("input", {bubbles: true}));
  }
}
function down(event) {
  if (window.placementRunning?.()) return;  // 這一頁這一份正在搜擺位：平面圖上的拖曳先鎖住（#1735 第 4 條）
  const handle = event.target.closest?.("[data-drag]");
  if (!handle || event.button !== 0) return;
  if (handle.dataset.drag === "remove") {
    const row = byId("keep-out").querySelectorAll(".box-row")[Number(handle.dataset.row)];
    row?.querySelector("button")?.click();
    return;
  }
  // 「現在」那幾格停用（照選的前牆量不出能用的現在位置，search_start.js 的 nowAway／drawNowAway）：現在的喇叭與主位不收拖，
  // 不然拖了寫進停用的格子、存不進去又擋開跑（主線審查第一步包二審查 M2；只看停用與否，不看前牆是不是最近那面，複查 M-A）。
  if (handle.dataset.drag.startsWith("now-") && byId("now-front")?.disabled) return;
  const at = where(event);
  if (!at) return;
  drag = {kind: handle.dataset.drag, pointer: event.pointerId, from: at};
  if (drag.kind === "now-speaker" && view.now) {
    // 抓的是中線哪一側那一支：往外拉間距變寬、往中線拉變窄。
    const across = view.now.across === 0 ? at.x : at.y;
    drag.start = {front: number("now-front"), spacing: number("now-spacing"), side: Math.sign(across - view.now.mid) || 1,
      spread: view.now.spread ?? [0, 0]};
  }
  if (handle.dataset.row !== undefined) {
    drag.row = byId("keep-out").querySelectorAll(".box-row")[Number(handle.dataset.row)];
    drag.box = [...drag.row.querySelectorAll("input")].map((input) => Number(input.value));
  }
  byId("ss-plan").setPointerCapture(event.pointerId);
  event.preventDefault();
}
function move(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  const at = where(event);
  if (at) moveTo(at);
}
function up(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  const moved = drag.kind.startsWith("now-");
  drag = null;
  // 拖的是現在的喇叭或主位：放開才存回方案（search_start.js 聽「現在」那幾格的 change）。
  if (moved) byId("now-front").dispatchEvent(new Event("change", {bubbles: true}));
  else byId("ss-plan").dispatchEvent(new Event("change", {bubbles: true}));
}
let queued = 0;
function later() { cancelAnimationFrame(queued); queued = requestAnimationFrame(draw); }
window.drawSearchPlan = later;
// 3D 畫這份方案；搜擺位結果選了一組，就畫那一組的喇叭、座位與家具（同平面圖上的實心那一組）。
window.room3dScheme = () => {
  const doc = window.searchSchemeDocument?.();
  const placed = window.searchChosenPlacement?.();
  if (placed?.scene) return {scene: placed.scene, speakers: placed.speakers,
    receiver_set: placed.receiver_set, channel_group: placed.channel_group,
    speaker_setup: placed.speaker_setup, furniture: placed.furniture};
  if (!placed || !doc) return doc ?? null;
  const speakers = Object.fromEntries(Object.entries(doc.speakers || {}).map(([key, value]) => [key, {...value, ...(placed.speakers?.[key] || {})}]));
  const points = (doc.receiver_set?.points || []).map((point) => ({...point, position_m: placed.receivers?.[point.receiver_id] ?? point.position_m}));
  return {...doc, speakers, receiver_set: {...doc.receiver_set, points}, furniture: placed.furniture ?? doc.furniture};
};
function show(view) {
  for (const [id, name] of [["view-plan", "plan"], ["view-3d", "3d"]]) byId(id)?.setAttribute("aria-pressed", String(view === name));
  byId("ss-plan").toggleAttribute("hidden", view !== "plan");  // svg 沒有 .hidden 這個屬性
  if (byId("pr-visuals").hidden) byId("room-3d").hidden = view !== "3d";
  byId("add-keep-out").hidden = view !== "plan";
  if (view !== "plan" && byId("plan-zoom")) byId("plan-zoom").hidden = true;
  if (view === "3d") window.drawRoom3d?.(); else later();
}
window.addEventListener("DOMContentLoaded", () => {
  byId("plan-zoom")?.addEventListener("click", () => {
    const zoom = byId("plan-zoom"), on = zoom.getAttribute("aria-pressed") !== "true";
    zoom.setAttribute("aria-pressed", String(on));
    zoom.textContent = on ? "看全圖" : "放大";
    later();
  });
  byId("view-plan")?.addEventListener("click", () => show("plan"));
  byId("view-3d")?.addEventListener("click", () => show("3d"));
  for (const id of ["form-block", "scheme-block"]) {
    byId(id)?.addEventListener("input", later);
    byId(id)?.addEventListener("change", later);
  }
  byId("form-block")?.addEventListener("click", later);
  window.addEventListener("resize", later);
  const svg = byId("ss-plan");
  svg?.addEventListener("pointerdown", down);
  svg?.addEventListener("pointermove", move);
  for (const kind of ["pointerup", "pointercancel"]) svg?.addEventListener(kind, up);
});
// 02 載入共用的平面圖座標換算，等它讀完再補畫一次。
import("/static/plan.js").then(later, () => {
  byId("plan-note").textContent = "讀不到平面圖的座標換算。";
});
})();
