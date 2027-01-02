"use strict";

window.zoneMaterialPicker = (() => {
  // 構造分四類篩（#2296：可調與固定成品合成一份清單，每一列自己寫「調厚度／固定規格」）；搜尋的字照舊分到穿孔、開縫那一層。
  const filterKinds = [
    ["porous", "棉・布", ["porous"]], ["panel", "槽・孔板", ["slotted", "perforated"]],
    ["board", "薄板・VPR", ["board"]], ["other", "其他", ["other"]],
  ];
  const quickFilters = [["favorites", "★ 我的收藏"], ["recent", "最近使用"]];
  const firstBatchSize = 6;

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }
  function control(text, action, pressed) {
    const button = node("button", "", text);
    button.type = "button";
    button.onclick = action;
    if (pressed !== undefined) button.setAttribute("aria-pressed", String(pressed));
    return button;
  }
  function construction(entry) {
    const source = entry.curve_entry ?? entry;
    const layers = source.layers ?? source.material?.layers ?? [...(entry.front ?? []), entry.porous].filter(Boolean);
    const kinds = layers.map(layer => layer.kind);
    if (kinds.includes("slotted")) return "slotted";
    if (kinds.some(kind => kind === "perforated" || kind === "micro_perforated")) return "perforated";
    if (kinds.includes("board") || source.structure === "vpr") return "board";
    if (kinds.some(kind => kind === "porous" || kind === "fabric")) return "porous";
    return "other";
  }
  function markName(row, query) {
    const label = row.querySelector(".zv-material strong");
    const name = label.textContent;
    const at = query ? name.toLowerCase().indexOf(query) : -1;
    if (at >= 0) label.replaceChildren(name.slice(0, at), node("mark", "", name.slice(at, at + query.length)), name.slice(at + query.length));
  }
  function searchText(entry, family, wall) {
    const types = {
      porous: "棉 布 多孔吸音",
      perforated: "穿孔 開孔 微孔板 共振吸音",
      slotted: "開縫 開槽 共振吸音",
      board: "薄板 共振吸音",
      other: "其他",
    };
    const windowEntry = entry.placement?.group === "door_window" ||
      (entry.placement?.group === "surface_itself" &&
        (entry.label.includes("窗") || /(?:^|_)window(?:_|$)/.test(entry.id)));
    const windowAlias = windowEntry && /玻璃|glass/i.test(entry.id + entry.label) ? "玻璃窗" : "";
    const location = entry.placement?.surfaces?.length === 1
      ? ({floor: "地板", ceiling: "天花"})[entry.placement.surfaces[0]] : "";
    const surface = entry.placement?.family === "surface" && entry.placement.surfaces.includes(wall)
      ? ({floor: "地板", ceiling: "天花"})[wall] : "";
    return [entry.label, entry.id, entry.model, types[family], windowAlias, location, surface].filter(Boolean).join(" ").toLowerCase();
  }

  function shortcuts(state, counts, callbacks, repaint) {
    const bar = node("div", "mp-quick");
    for (const [key, title] of quickFilters) {
      const chip = control(`${title} ${counts[key]}`, () => {
        state[key] = !state[key];
        repaint();
        document.getElementById(chip.id)?.focus({preventScroll: true});
      }, Boolean(state[key]));
      chip.id = `zone-material-${key}`;
      bar.append(chip);
    }
    if (callbacks.onlyCandidates) bar.append(callbacks.onlyCandidates);
    return bar;
  }

  // 選三種以上已選框收成一行（PR #2029 第一輪審查擋項 3）：標籤多了會疊成好幾行、把材料清單往下推出中段（產品預設三種玻璃棉
  // 1120 寬就一筆都看不到），修前標籤那一格還自己捲（中段之外第二條捲軸）。收起時只寫數量與「看全部」，標籤真的收起來
  // （不在 Tab 順序裡、沒有截一半的字）；按「看全部」整排列出標籤，照樣點標籤跳到那一列、按 ✕ 拿掉，標籤那一格不限高、不另捲，
  // 太長就由面板中段捲。剛勾的那一種收在裡面時，數量那一格閃一下。一兩種照舊直接排標籤。
  const FOLD_AT = 3;

  function freshMark(target, id, fresh) {
    if (fresh?.id !== id) return;
    const elapsed = performance.now() - fresh.at;
    if (elapsed < 850) {
      target.classList.add("mp-fresh");
      target.style.animationDelay = `-${elapsed}ms`;
    }
  }

  function pickedSummary(ids, usable, tooDeep, fresh, callbacks, reveal, single, state) {
    const box = node("div", "mp-picked");
    box.id = "zone-panel-picked";
    if (!ids.length) box.classList.add("mp-empty");  // 還沒選：中性框，不用完成的顏色（#2010）
    const head = node("div", "mp-picked-head");
    const tags = node("div", "mp-tags");
    tags.id = "zone-panel-picked-tags";
    const folds = !single && ids.length >= FOLD_AT;
    if (single) {
      tags.append(node("strong", "", ids.length ? "已指定：" : "還沒指定材料"));
      head.append(tags);
    } else {
      const count = `這一區已選 ${ids.length} 種`;
      head.append(node("strong", "", usable === null || usable === ids.length ? count : `${count}，實際可用 ${usable} 種`));
    }
    if (folds) {
      const more = control("", () => show(!state.tagsOpen));
      more.id = "zone-panel-picked-more";
      more.className = "mp-more";
      more.setAttribute("aria-controls", tags.id);
      const show = open => {
        state.tagsOpen = open;
        box.classList.toggle("mp-tags-open", open);
        tags.hidden = !open;
        more.textContent = open ? "收起" : "看全部";
        more.setAttribute("aria-expanded", String(open));
      };
      head.append(more);
      show(Boolean(state.tagsOpen));
      if (!state.tagsOpen && fresh) freshMark(head.querySelector("strong"), fresh.id, fresh);
    }
    for (const id of ids) {
      const name = callbacks.name(id);
      const tag = node("span", tooDeep.has(id) ? "mp-tag mp-out" : "mp-tag");
      freshMark(tag, id, fresh);
      const remove = control("✕", () => callbacks.remove(id));
      remove.setAttribute("aria-label", `拿掉 ${name}`);
      tag.append(control(name, () => reveal(id)), remove);
      tags.append(tag);
    }
    box.append(head);
    if (!single) box.append(tags);
    // 「點標籤會跳到清單上那一列」那一句拿掉（#2025 第 5 項）：已選框收成一兩行，中段留給材料清單。
    const words = callbacks.previous ? `沿用上一塊（${callbacks.previous}），改了只動這一塊。` : "";
    if (words) box.append(node("p", "", words));
    return box;
  }

  function searchStatus(row, id, picked, previous, recent, freshLabel) {
    const status = picked.has(id) ? (previous && !previous.includes(id) ? freshLabel : "已在這一區") :
      recent.includes(id) ? "最近用過" : "";
    if (status) row.querySelector(".zv-material > .zv-description")?.append(node("span", "mp-search-state", ` · ${status}`));
  }

  function visibleRadios(container) {
    return [...container.querySelectorAll('[role="radio"]:not([hidden])')];
  }

  function radioTabStop(container) {
    const visible = visibleRadios(container);
    const stop = visible.find(row => row.getAttribute("aria-checked") === "true") ?? visible[0];
    for (const row of container.querySelectorAll('[role="radio"]')) row.tabIndex = row === stop ? 0 : -1;
  }

  function radioGroup(container) {
    container.id = "zone-panel-material";
    container.setAttribute("role", "radiogroup");
    container.setAttribute("aria-label", "指定材料哪一種");
    container.onkeydown = event => {
      const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
      if (!step || event.isComposing) return;
      const rows = visibleRadios(container);
      const index = rows.indexOf(event.target);
      if (index < 0) return;
      event.preventDefault();
      const next = rows[(index + step + rows.length) % rows.length];
      next.focus();
      next.click();
    };
  }

  // firstRow：清單最上面那一列（最佳化是「也可以不貼」、指定是「照現在貼的，不換」）；notes：排在已選框與清單之間的提醒。
  function build({catalog, ids, firstRow, notes = [], usable = null, tooDeep = new Map(), single = false, savedFixedId, wall, state, callbacks}) {
    const root = node("div", "mp-view");
    const input = node("input", "zv-find");
    input.id = "zone-panel-picker-search";
    input.type = "search";
    input.placeholder = `在全部 ${catalog.length} 種材料裡找：名稱、構造、型號`;
    input.setAttribute("aria-label", "找材料");
    input.value = state.query ?? "";
    const listing = node("div");
    listing.id = "zone-panel-picker";
    const choices = node("div");
    if (single) radioGroup(choices);
    const found = node("p", "mp-found");
    found.setAttribute("role", "status");
    const filterBar = node("div", "mp-filters");
    filterBar.id = "zone-material-filters";
    const picked = new Set(ids);
    const beforeEdits = single ? [savedFixedId] : state.history?.map(step => step.order ?? step.fields?.order).find(Boolean);
    const entries = catalog.map(entry => {
      const family = construction(entry);
      const kind = filterKinds.find(([, , families]) => families.includes(family))[0];
      return {entry, kind, words: searchText(entry, family, wall)};
    });
    const filters = state.materialFilters ??= {};
    const shownAll = state.materialMore ??= {};
    const reveal = id => {
      if (entries.some(item => item.entry.id === id)) {
        input.value = "";
        state.query = "";
        state.favorites = state.recent = state.candidatesOnly = false;
        shownAll.list = true;
        filters.list = [];
        state.materialReveal = id;
        paint();
      }
      const row = document.getElementById(`zone-panel-${single ? "material" : "pick"}-${id}`);
      row?.scrollIntoView({block: "center"});
      row?.focus({preventScroll: true});
    };
    const paint = () => {
      const query = input.value.trim().toLowerCase();
      if (firstRow) firstRow.hidden = Boolean(query);
      const prefs = window.materialPreferences.current();
      const quickMode = Boolean(state.favorites || state.recent);
      const filterKey = useQuick => (query ? "search-" : "") + (useQuick ? "quick-" : "") + "list";
      const filtersFor = useQuick => filters[filterKey(useQuick)] ?? [];
      const available = entries.filter(item => {
        const id = item.entry.id;
        return (query ? item.words.includes(query) : id === state.materialReveal || !callbacks.browse || callbacks.browse(item.entry)) &&
          (!state.candidatesOnly || callbacks.usable(id));
      });
      const passesShortcuts = (id, enabled) => quickFilters.every(([key]) => !enabled[key] || prefs[key].includes(id));
      const kindMatches = (item, active) => !active.length || active.includes(item.kind);
      const counts = Object.fromEntries(quickFilters.map(([key]) => {
        const enabled = {favorites: state.favorites, recent: state.recent, [key]: true};
        return [key, available.filter(item => passesShortcuts(item.entry.id, enabled) && kindMatches(item, filtersFor(true))).length];
      }));
      const matches = available.filter(({entry: {id}}) => passesShortcuts(id, state) &&
        (!callbacks.nested?.has(id) || query || quickMode || id === state.materialReveal || picked.has(id)));
      const key = filterKey(quickMode), active = filtersFor(quickMode);
      const visible = matches.filter(item => kindMatches(item, active));
      const chips = node("div", "mp-chips");
      const chip = (kind, label, count, pressed, next) => {
        const item = control(`${label} ${count}`, () => {
          filters[key] = next;
          shownAll[key] = false;
          paint();
          document.getElementById(item.id)?.focus({preventScroll: true});
        }, pressed);
        item.id = `zone-material-kind-${kind}`;
        chips.append(item);
      };
      chip("all", "全部", matches.length, !active.length, []);
      for (const [kind, label] of filterKinds) {
        const count = matches.filter(item => item.kind === kind).length, pressed = active.includes(kind);
        // 0 種的構造鈕不畫（按了也是空的）；正按著的留著，才放得掉。
        if (count || pressed) chip(kind, label, count, pressed, pressed ? active.filter(other => other !== kind) : [...active, kind]);
      }
      filterBar.replaceChildren(chips, shortcuts(state, counts, callbacks, paint));
      found.hidden = !query && visible.length > 0;
      found.textContent = query
        ? `在 ${catalog.length} 種裡找到 ${matches.length} 種，篩選後 ${visible.length} 種。清掉搜尋就回到完整清單。`
        : "目前篩選沒有符合的材料。";
      if (query && !matches.length) found.textContent = `沒有符合「${input.value.trim()}」的材料。`;
      // 已選的在最前面，接著是程式能調厚度的，再來是固定規格；搜尋時按不下去的排最後。
      const rank = ({entry}) => {
        if (state.recent) return prefs.recent.indexOf(entry.id);
        if (!single && picked.has(entry.id)) return 0;
        if (query && callbacks.selectable && !callbacks.selectable(entry)) return 3;
        return entry.kind === "optimizable" ? 1 : 2;
      };
      const ordered = [...visible].sort((left, right) => rank(left) - rank(right));
      const limited = shownAll[key] ? ordered : ordered.slice(0, firstBatchSize);
      // 單選時保留搜尋結果的順序，讓方向鍵從這一筆接著往下走。
      if (single && !shownAll[key] && !limited.some(({entry}) => picked.has(entry.id))) {
        const checked = ordered.find(({entry}) => picked.has(entry.id));
        if (checked) limited[limited.length - 1] = checked;
      }
      if (listing.isConnected) callbacks.unwatch(listing);
      const section = node("section", "mp-group");
      section.id = "zone-material-list";
      if (firstRow) section.append(firstRow);
      for (const [index, {entry}] of limited.entries()) {
        const row = callbacks.row(entry);
        if (index < firstBatchSize) row.dataset.pickerFirstBatch = "";
        if (single) row.querySelector('[role="radio"]').addEventListener("click", () => {
          filters[key] = active;  // 換選時保持剛才正在看的構造，尤其是從整份清單按方向鍵時。
        }, {capture: true});
        markName(row, query);
        if (query) searchStatus(row, entry.id, picked, beforeEdits, prefs.recent, single ? "剛選的" : "剛勾的");
        section.append(row);
      }
      if (ordered.length > firstBatchSize) section.append(control(shownAll[key] ? "收起多列" : `再顯示 ${ordered.length - firstBatchSize} 種 ▾`, () => {
        shownAll[key] = !shownAll[key];
        paint();
        listing.querySelector(`#${section.id} > button:last-child`)?.focus({preventScroll: true});
      }));
      listing.replaceChildren(section);
      if (single) radioTabStop(choices);
      if (listing.isConnected) callbacks.watch(listing);
    };
    input.oninput = () => {
      if (state.query !== input.value) {
        for (const key of ["search-list", "search-quick-list"]) {
          delete filters[key];
          delete shownAll[key];
        }
      }
      state.query = input.value;
      paint();
    };
    input.onkeydown = event => {
      if (event.isComposing || !input.value) return;
      if (event.key === "Escape") {
        event.preventDefault();
        input.value = ""; input.oninput();
      } else if (event.key === "Enter") {
        const first = [...listing.querySelectorAll(".zv-material:enabled:not([aria-checked=true]):not([data-remove-only])")]
          .find(row => row.getClientRects().length);
        if (!first) return;
        event.preventDefault();
        input.value = ""; state.query = "";
        first.click();
        document.getElementById(input.id)?.focus({preventScroll: true});
      }
    };
    // 由上而下（#2296）：找材料、篩選、這一區已選，接著才是單一清單；先找、先篩，再在下面勾。
    choices.append(listing);
    root.append(input, found, filterBar, pickedSummary(ids, usable, tooDeep, state.materialFresh, callbacks, reveal, single, state), ...notes);
    root.append(choices);
    paint();
    return root;
  }
  return {build};
})();
