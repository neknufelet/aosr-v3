"use strict";

window.zoneMaterialPicker = (() => {
  const constructions = {
    porous: "棉、布", perforated: "穿孔、微孔板", slotted: "開縫板", board: "薄板、鋼板", other: "其他",
  };
  const types = [
    ["adjustable", "可以調整", "程式會調厚度或空腔"],
    ["fixed", "固定不動", "照產品原樣，不調"],
  ];
  const quickFilters = [["favorites", "★ 我的收藏"], ["recent", "最近使用"]];
  const firstBatchSize = 4;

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

  function groupSummary(data, selected, out, matches, query) {
    const [, title, help] = data;
    const summary = node("summary");
    const count = node("span", "mp-count", `已選 ${selected}／共 ${matches.total}`);
    if (query) count.append(node("small", "", `符合 ${matches.visible} 種`));
    if (out) count.append(node("small", "mp-warning", `${out} 種放不下`));
    summary.append(node("strong", "", title), node("small", "", help), count);
    return summary;
  }

  function shortcuts(state, prefs, counts, callbacks, repaint) {
    const bar = node("div", "mp-quick");
    for (const [key, title] of quickFilters) {
      bar.append(control(`${title} ${counts[key]}`, () => {
        state[key] = !state[key];
        repaint();
      }, Boolean(state[key])));
    }
    if (!callbacks.applyGroup) return bar;
    const groups = node("select");
    groups.setAttribute("aria-label", "我的材料組");
    const prompt = node("option", "", "我的材料組：選一組套用");
    prompt.value = "";
    groups.append(prompt);
    for (const name of Object.keys(prefs.groups)) groups.append(new Option(name, name));
    groups.onchange = () => {
      if (groups.value) callbacks.applyGroup(groups.value, prefs.groups[groups.value]);
      groups.value = "";
    };
    bar.append(groups);
    return bar;
  }

  // 選三種以上已選框收成一行（PR #2029 第一輪審查擋項 3）：標籤多了會疊成好幾行、把材料清單往下推出中段（產品預設三種玻璃棉
  // 1120 寬就一筆都看不到），修前標籤那一格還自己捲（中段之外第二條捲軸）。收起時只寫數量、「看全部」與 ⋯，標籤真的收起來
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
    if (callbacks.save) {
      const menu = control("⋯", callbacks.save);
      menu.className = "mp-menu";
      menu.setAttribute("aria-label", "存成材料組");
      head.append(menu);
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
    return [...container.querySelectorAll('[role="radio"]:not([hidden])')].filter(row => !row.closest("details:not([open])"));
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
    container.addEventListener("toggle", () => radioTabStop(container), true);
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

  function build({catalog, ids, beforeGroups, usable = null, tooDeep = new Map(), single = false, savedFixedId, wall, state, callbacks}) {
    const root = node("div", "mp-view");
    const input = node("input", "zv-find");
    input.id = "zone-panel-picker-search";
    input.type = "search";
    input.placeholder = `在全部 ${catalog.length} 種材料裡找：名稱、構造、型號`;
    input.setAttribute("aria-label", "找材料");
    input.value = state.query ?? "";
    const listing = node("div");
    listing.id = "zone-panel-picker";
    const choices = single ? node("div") : root;
    if (single) radioGroup(choices);
    const found = node("p", "mp-found");
    found.setAttribute("role", "status");
    const quick = node("div");
    const picked = new Set(ids);
    const beforeEdits = single ? [savedFixedId] : state.history?.[0]?.order;
    const entries = catalog.map(entry => {
      const family = construction(entry);
      return {entry, family, type: entry.kind === "optimizable" ? "adjustable" : "fixed", words: searchText(entry, family, wall)};
    });
    const selectedFamilies = type => [...new Set(entries.filter(item => item.type === type && picked.has(item.entry.id)).map(item => item.family))];
    const filters = state.materialFilters ??= {};
    const opened = state.materialOpen ??= {};
    const shownAll = state.materialMore ??= {};
    const listedTypes = single ? types.filter(([type]) => type === "fixed") : types;
    const reveal = id => {
      const foundEntry = entries.find(item => item.entry.id === id);
      if (foundEntry) {
        input.value = "";
        state.query = "";
        state.favorites = state.recent = state.candidatesOnly = false;
        opened[foundEntry.type] = shownAll[foundEntry.type] = true;
        filters[foundEntry.type] = [];
        state.materialReveal = id;
        paint();
      }
      const row = document.getElementById(`zone-panel-${single ? "material" : "pick"}-${id}`);
      row?.scrollIntoView({block: "center"});
      row?.focus({preventScroll: true});
    };
    const paint = () => {
      const query = input.value.trim().toLowerCase();
      if (single && beforeGroups) beforeGroups.hidden = Boolean(query);
      const prefs = window.materialPreferences.current();
      const quickMode = Boolean(state.favorites || state.recent);
      const filterKey = (type, useQuick) => (query ? "search-" : "") + (useQuick ? "quick-" : "") + type;
      const filtersFor = (type, useQuick) => filters[filterKey(type, useQuick)] ?? (query || useQuick ? [] : selectedFamilies(type));
      const available = entries.filter(item => {
        const id = item.entry.id;
        return (query ? item.words.includes(query) : id === state.materialReveal || !callbacks.browse || callbacks.browse(item.entry)) &&
          (!state.candidatesOnly || callbacks.usable(id));
      });
      const passesShortcuts = (id, enabled) => quickFilters.every(([key]) => !enabled[key] || prefs[key].includes(id));
      const constructionMatches = (item, active) => !active.length || active.includes(item.family);
      const counts = Object.fromEntries(quickFilters.map(([key]) => {
        const enabled = {favorites: state.favorites, recent: state.recent, [key]: true};
        return [key, available.filter(item => passesShortcuts(item.entry.id, enabled) &&
          constructionMatches(item, filtersFor(item.type, true))).length];
      }));
      quick.replaceChildren(shortcuts(state, prefs, counts, callbacks, paint));
      const matches = available.filter(({entry: {id}}) => passesShortcuts(id, state) &&
        (!callbacks.nested?.has(id) || query || quickMode || id === state.materialReveal || picked.has(id)));
      const groups = listedTypes.map(data => {
        const [type] = data, key = filterKey(type, quickMode);
        const rows = matches.filter(item => item.type === type);
        const selected = rows.filter(item => picked.has(item.entry.id));
        const active = filtersFor(type, quickMode);
        const visible = rows.filter(item => constructionMatches(item, active));
        return {data, type, key, rows, selected, active, visible};
      });
      const totalShown = groups.reduce((sum, group) => sum + group.visible.length, 0);
      found.hidden = !query && totalShown > 0;
      found.textContent = query
        ? `在 ${catalog.length} 種裡找到 ${matches.length} 種，篩選後 ${totalShown} 種。清掉搜尋就回到原本的摺疊。`
        : "目前篩選沒有符合的材料。";
      if (query && !matches.length) found.textContent = `沒有符合「${input.value.trim()}」的材料。`;
      if (listing.isConnected) callbacks.unwatch(listing);
      listing.replaceChildren(...groups.map(group => {
        const {data, type, key, rows, selected, active, visible} = group;
        const section = node("details", "mp-group");
        section.id = type === "adjustable" ? "zone-material-adjustable" : "zone-material-fixed";
        const openByDefault = query || quickMode ? rows.length > 0 : single || selectedFamilies(type).length > 0;
        section.open = opened[key] ?? openByDefault;
        const missed = selected.filter(item => tooDeep.has(item.entry.id)).length;
        const heading = groupSummary(data, selected.length, missed,
          {total: rows.length, visible: visible.length}, query);
        heading.onclick = () => { opened[key] = !section.open; };
        section.addEventListener("toggle", () => {
          if (section.open && section.isConnected) callbacks.watch(section);
        });
        section.append(heading);
        const chips = node("div", "mp-chips");
        for (const [family, label] of Object.entries(constructions)) {
          const count = rows.filter(item => item.family === family).length;
          // 0 種的構造鈕不畫（按了也是空的）；正按著的留著，才放得掉（#2025 第 5 項：可以調整那組常常只剩一兩顆，排成一行）。
          if (!count && (query || !active.includes(family))) continue;
          const chip = control(`${label} ${count}`, () => {
            filters[key] = active.includes(family) ? active.filter(item => item !== family) : [...active, family];
            shownAll[key] = false;
            paint();
            document.getElementById(chip.id)?.focus({preventScroll: true});
          }, active.includes(family));
          chip.id = `zone-material-${key}-${family}`;
          chips.append(chip);
        }
        const alone = chips.childElementCount < 2;  // 只有一種構造，沒得挑：排在材料後面，不佔最上面一行（#2103）
        if (!alone) section.append(chips);
        const rank = ({entry}) => {
          if (state.recent) return prefs.recent.indexOf(entry.id);
          if (!single && picked.has(entry.id)) return 0;
          return query && callbacks.selectable && !callbacks.selectable(entry) ? 2 : 1;
        };
        const ordered = [...visible].sort((left, right) => rank(left) - rank(right));
        const limited = shownAll[key] ? ordered : ordered.slice(0, firstBatchSize);
        // 單選時保留搜尋結果的順序，讓方向鍵從這一筆接著往下走。
        if (single && !shownAll[key] && !limited.some(({entry}) => picked.has(entry.id))) {
          const checked = ordered.find(({entry}) => picked.has(entry.id));
          if (checked) limited[limited.length - 1] = checked;
        }
        for (const [index, {entry}] of limited.entries()) {
          const row = callbacks.row(entry);
          if (index < firstBatchSize) row.dataset.pickerFirstBatch = "";
          if (single) row.querySelector('[role="radio"]').addEventListener("click", () => {
            // 換選時保持剛才正在看的分類及構造，尤其是從整份清單按方向鍵時。
            opened[key] = section.open;
            filters[key] = active;
          }, {capture: true});
          markName(row, query);
          if (query) searchStatus(row, entry.id, picked, beforeEdits, prefs.recent, single ? "剛選的" : "剛勾的");
          section.append(row);
        }
        if (alone) section.append(chips);
        if (ordered.length > firstBatchSize) section.append(control(shownAll[key] ? "收起多列" : `再顯示 ${ordered.length - firstBatchSize} 種 ▾`, () => {
          shownAll[key] = !shownAll[key];
          paint();
          listing.querySelector(`#${section.id} > button:last-child`)?.focus({preventScroll: true});
        }));
        return section;
      }));
      if (single) radioTabStop(choices);
      if (listing.isConnected) callbacks.watch(listing);
    };
    input.oninput = () => {
      if (state.query !== input.value) {
        for (const [type] of types) for (const key of [`search-${type}`, `search-quick-${type}`]) {
          delete opened[key];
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
        const first = [...listing.querySelectorAll("details[open] .zv-material:enabled:not([aria-checked=true]):not([data-remove-only])")]
          .find(row => row.getClientRects().length);
        if (!first) return;
        event.preventDefault();
        input.value = ""; state.query = "";
        first.click();
        document.getElementById(input.id)?.focus({preventScroll: true});
      }
    };
    // 面板一打開就要看得到材料（#2103）：上面只留找材料那一格，接著就是清單；已選的、收藏與材料組排在清單後面。
    root.append(input, found);
    if (single && beforeGroups) choices.append(beforeGroups);
    choices.append(listing);
    if (!single && beforeGroups) choices.append(beforeGroups);
    if (single) root.append(choices);
    root.append(pickedSummary(ids, usable, tooDeep, state.materialFresh, callbacks, reveal, single, state), quick);
    paint();
    return root;
  }
  return {build};
})();
